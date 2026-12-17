"""NaVILA-Dataset annotations as training samples for the Laya-native student.

One annotation row is `{"video_id": "<episode>-<decision>", "q": instruction, "a": answer sentence,
"frames": ["<episode>/frame_0.jpg", ..., current frame]}`. There are no poses and no low-level actions.
"""
import gzip
import json
import os
import random
import re
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from .questions import MIRROR, NUM_ACTIONS, QUESTION, answer_index

NUM_FRAMES = 8


# ------------------------------------------------------------------------------ instructions

def clean_instruction(q: str) -> str:
    """NaVILA's instruction clean-up, same as `LazyVLNCEDataset.__getitem__` (llava/data/dataset.py)."""
    q = q.replace("\r\n", " ").replace("\n", " ")
    q = re.sub(r"(?<=\.\s)([a-z])", lambda m: m.group().upper(), q.capitalize())
    return re.sub(r"\s+\.", ".", q)


# Copied from LayaNav (laya_base/internnav/dataset/laya_s2_dataset.py), unchanged.
_SWAP_WORD = re.compile(r"\b(counter-?clockwise|anti-?clockwise|clockwise|left|right)(?=(?:most|hand|wards?)?\b)",
                        re.IGNORECASE)
# "right" / "left" that are no direction: such instructions are not mirrored (rather than swapped wrongly)
_NOT_DIRECTION = re.compile(
    r"\ball right\b|\bright\s+(?:in front|next|there|here|away|now|behind|beside|below|above|under|inside|outside)\b"
    r"|\b(?:you|you've|have|has|had|just|we|we've|i)\s+left\b|\bleft\s+(?:over|behind)\b",
    re.IGNORECASE,
)
_NOT_ENGLISH = re.compile(r"[^\x00-\x7f‘’“”]")  # e.g. the RxR Hindi / Telugu instructions


def _swapped(m) -> str:
    w = m.group(0)
    low = w.lower()
    t = {"left": "right", "right": "left", "clockwise": "counterclockwise"}.get(low, "clockwise")
    return t.upper() if w.isupper() and len(w) > 1 else (t.capitalize() if w[0].isupper() else t)


def is_english(text: str) -> bool:
    return _NOT_ENGLISH.search(text) is None


def mirror_instruction(text: str) -> Optional[str]:
    """The instruction for the left-right mirrored scene, or None when it cannot be mirrored safely
    (not English, or "right" / "left" used as no direction)."""
    if _NOT_ENGLISH.search(text) or _NOT_DIRECTION.search(text):
        return None
    return _SWAP_WORD.sub(_swapped, text)


# ------------------------------------------------------------------------------------ frames

def frame_slots(n_frames: int, num_frames: int = NUM_FRAMES) -> List[int]:
    """Which frame each of the `num_frames` slots shows, as NaVILA picks them; -1 is a black padding frame.

    Same rule as `vlnce_frame_sampling` (llava/mm_utils.py) and `sample_and_pad_images`
    (evaluation/vlnce_baselines/navila_trainer.py): pad at the front up to `num_frames`, take
    `num_frames - 1` evenly spaced frames from the start, then the latest frame.
    """
    if n_frames < 1:
        raise ValueError("n_frames must be at least 1, got %r" % (n_frames,))
    pad = max(0, num_frames - n_frames)
    length = n_frames + pad
    picked = np.linspace(0, length - 1, num=num_frames - 1, endpoint=False, dtype=int).tolist() + [length - 1]
    return [i - pad if i >= pad else -1 for i in picked]


# --------------------------------------------------------------------------------------- rows

class Row(NamedTuple):
    source: str         # "r2r", "rxr"
    video_id: str       # "<episode>-<decision>"
    episode: str
    step: int           # decision index inside the episode, 0-based; the last one is the stop
    instruction: str    # as written in the annotation
    label: int          # index into questions.ANSWERS
    n_frames: int       # frames frame_0 .. frame_{n-1}; the last one is the current view
    prefix: str         # "<episode>/"

    @property
    def key(self) -> str:
        return "%s:%s" % (self.source, self.video_id)

    def frame(self, i: int) -> str:
        return "%sframe_%d.jpg" % (self.prefix, i)


def load_rows(path: str, source: str, english_only: bool = True, dedupe: bool = False) -> List[Row]:
    """Rows of one `annotations.json`. The file already repeats some samples for balance (R2R: stop x3 and
    30/45 degree turns x2, RxR: stop x5); `dedupe=True` keeps one row per `video_id`."""
    with open(path) as f:
        data = json.load(f)
    rows, seen, texts = [], set(), {}
    for x in data:
        vid = x["video_id"]
        if dedupe:
            if vid in seen:
                continue
            seen.add(vid)
        q = x["q"]
        if english_only and not is_english(q):
            continue
        frames = x["frames"]
        n = len(frames)
        prefix = frames[-1].rsplit("frame_", 1)[0]
        if frames[-1] != "%sframe_%d.jpg" % (prefix, n - 1) or frames[0] != "%sframe_0.jpg" % prefix:
            raise ValueError("%s: frames are not frame_0..frame_%d (%s .. %s)" % (vid, n - 1, frames[0], frames[-1]))
        episode, step = vid.rsplit("-", 1)
        rows.append(Row(source, vid, episode, int(step), texts.setdefault(q, q), answer_index(x["a"]), n, prefix))
    return rows


def low_level_actions(rows: Sequence[Row]) -> Dict[str, List[int]]:
    """Per episode ("<source>:<episode>"), the low-level action taken at every frame (0 stop, 1 forward,
    2 left, 3 right), rebuilt from the answers. Raises if a decision's frame count does not match."""
    from .questions import low_level

    episodes: Dict[str, Dict[int, Row]] = {}
    for r in rows:
        episodes.setdefault("%s:%s" % (r.source, r.episode), {})[r.step] = r
    out = {}
    for ep, steps in episodes.items():
        actions = []
        for s in sorted(steps):
            r = steps[s]
            if r.n_frames != len(actions) + 1:
                raise ValueError("%s step %d: %d frames but %d actions before it" % (ep, s, r.n_frames, len(actions)))
            action, repeat = low_level(r.label)
            actions += [action] * repeat
        out[ep] = actions
    return out


def episode_poses(rows: Sequence[Row]) -> Dict[str, np.ndarray]:
    """Per episode ("<source>:<episode>"), every frame's pose [n_frames, 3] by dead reckoning of the actions its
    answers stand for (lightnav.pose). Only for sources whose answers are the actions taken (NaVILA's annotations,
    not a DAgger round, where the student's answer often ran instead)."""
    from .pose import dead_reckoning

    return {ep: dead_reckoning(a) for ep, a in low_level_actions(rows).items()}


def rollout_poses(episodes_jsonl: str, source: str) -> Dict[str, np.ndarray]:
    """Per DAgger rollout ("<source>:<episode>"), every frame's pose by dead reckoning of the actions that ran, which
    are the student's or the expert's ("run" of each decision in scripts/collect_dagger.py's episodes.jsonl; the
    frames between two decisions are the run answer's low-level steps)."""
    from .pose import dead_reckoning

    out = {}
    with open(episodes_jsonl) as f:
        for line in f:
            e = json.loads(line)
            actions = rollout_actions(e["rows"], "%s %s" % (episodes_jsonl, e["episode_id"]))
            out["%s:%s" % (source, e["episode_id"])] = dead_reckoning(actions)
    return out


def rollout_actions(rows: Sequence[Dict], where: str = "") -> List[int]:
    """The low-level actions a DAgger rollout ran up to its last decision (`rows` of scripts/collect_dagger.py's
    episodes.jsonl): the last decision's frame i is where the first i of them lead."""
    from .questions import low_level

    actions: List[int] = []
    for a, b in zip(rows, rows[1:]):
        action, repeat = low_level(a["run"])
        if b["frames"] - a["frames"] != repeat:
            raise ValueError("%s step %d: %d frames to the next decision, %r runs %d steps"
                             % (where, a["step"], b["frames"] - a["frames"], a["run"], repeat))
        actions += [action] * repeat
    return actions


# ---------------------------------------------------------------------------- validation split

def episode_scenes(path: str) -> Dict[str, str]:
    """`episode_id -> scene` from a VLN-CE episode file (`train.json.gz`)."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        data = json.load(f)
    return {str(e["episode_id"]): os.path.basename(e["scene_id"]).split(".")[0] for e in data["episodes"]}


def _text_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def rxr_episode_scenes(guide_path: str, rows: Sequence[Row]) -> Dict[str, str]:
    """`episode -> scene` for NaVILA's RxR rows, from the original RxR guide file (`rxr_train_guide.jsonl.gz`,
    public at storage.googleapis.com/rxr-data).

    NaVILA numbers RxR episodes differently from RxR's `instruction_id`, so episodes are matched by their instruction
    text (case and punctuation ignored). Raises KeyError for an episode whose text is missing from the file or belongs
    to more than one scene."""
    opener = gzip.open if guide_path.endswith(".gz") else open
    scans: Dict[str, Set[str]] = {}
    with opener(guide_path, "rt") as f:
        for line in f:
            x = json.loads(line)
            scans.setdefault(_text_key(x["instruction"]), set()).add(x["scan"])
    out, bad = {}, []
    for r in rows:
        if r.episode in out:
            continue
        found = scans.get(_text_key(r.instruction), set())
        if len(found) == 1:
            out[r.episode] = next(iter(found))
        else:
            bad.append(r.episode)
    if bad:
        raise KeyError("%d RxR episode(s) match no single scene by instruction text, e.g. %s" % (len(bad), bad[:3]))
    return out


def choose_val_scenes(scenes: Sequence[str], frac: float = 0.05, seed: int = 0) -> Set[str]:
    """About `frac` of the scenes. Depends only on the arguments, so every run holds out the same scenes."""
    names = sorted(set(scenes))
    return set(random.Random(seed).sample(names, max(1, round(len(names) * frac))))


def choose_val_episodes(episodes: Sequence[str], scenes: Optional[Dict[str, str]] = None,
                        frac: float = 0.05, seed: int = 0) -> Set[str]:
    """Validation episodes: whole scenes when `scenes` is given (about `frac` of the scenes), else about
    `frac` of the episodes. Depends only on the arguments, so every run holds out the same episodes."""
    episodes = sorted(set(episodes))
    if scenes is None:
        return set(random.Random(seed).sample(episodes, max(1, round(len(episodes) * frac))))
    missing = [e for e in episodes if e not in scenes]
    if missing:
        raise KeyError("%d episode(s) have no scene, e.g. %s" % (len(missing), missing[:3]))
    held = choose_val_scenes([scenes[e] for e in episodes], frac, seed)
    return {e for e in episodes if scenes[e] in held}


def make_val_split(episodes: Dict[str, Sequence[str]], scenes: Dict[str, Optional[Dict[str, str]]],
                   frac: float = 0.05, seed: int = 0):
    """`(validation episodes per source, held-out scenes or None)`.

    With scenes for every source, one set of scenes is held out of all of them: R2R and RxR share the MP3D training
    scenes, so choosing per source would put one source's validation scenes into the other's training data.
    Without scenes for every source, each source is split on its own (`choose_val_episodes`)."""
    if episodes and all(scenes.get(n) for n in episodes):
        for n, eps in episodes.items():
            missing = sorted({e for e in eps if e not in scenes[n]})
            if missing:
                raise KeyError("%s: %d episode(s) have no scene, e.g. %s" % (n, len(missing), missing[:3]))
        held = choose_val_scenes([scenes[n][e] for n, eps in episodes.items() for e in eps], frac, seed)
        return {n: {e for e in eps if scenes[n][e] in held} for n, eps in episodes.items()}, held
    return {n: choose_val_episodes(eps, scenes.get(n), frac, seed) for n, eps in episodes.items()}, None


def save_split(path: str, val: Dict[str, Set[str]], mode: str, held_scenes: Optional[Set[str]] = None) -> None:
    out = {"mode": mode, "val_episodes": {k: sorted(v) for k, v in val.items()}}
    if held_scenes is not None:
        out["held_scenes"] = sorted(held_scenes)
    with open(path, "w") as f:
        json.dump(out, f)


def load_split(path: str) -> Dict[str, Set[str]]:
    with open(path) as f:
        return {k: set(v) for k, v in json.load(f)["val_episodes"].items()}


def split_rows(rows: Sequence[Row], val: Dict[str, Set[str]]):
    """`(train, validation)`. Every copy of a sample goes to the same side, since the split is by episode."""
    train = [r for r in rows if r.episode not in val.get(r.source, ())]
    held = [r for r in rows if r.episode in val.get(r.source, ())]
    return train, held


# ------------------------------------------------------------------------------ teacher labels

class TeacherStore:
    """`keys.txt` + `teacher_probs.npy` ([N, 10] float), memory-mapped. Keys are `Row.key`. `root` is one folder or
    several read together (R2R / RxR labels and a DAgger round's, written by scripts/extract_teacher_probs.py into
    folders of their own); a key may be in only one of them.

    `agree_only`: a row's target mixes in the teacher only where the teacher's first choice is the row's label, as
    CLASH distils only its large model's right answers (design_C_review.md 5.10). On R2R that keeps 58% of the rows,
    and the stop target averages 0.95 instead of 0.63 (NaVILA's P(stop) on the stop rows is low)."""

    def __init__(self, root: Union[str, Sequence[str]], agree_only: bool = False):
        self.roots = [root] if isinstance(root, str) else list(root)
        self.agree_only = agree_only
        self.root = self.roots[0]
        self.index: Dict[str, Tuple[int, int]] = {}
        for j, r in enumerate(self.roots):
            with open(os.path.join(r, "keys.txt")) as f:
                for i, k in enumerate(f):
                    k = k.rstrip("\n")
                    if k in self.index:
                        raise ValueError("teacher key %s is in both %s and %s" % (k, self.roots[self.index[k][0]], r))
                    self.index[k] = (j, i)
        self._arr: List[Optional[np.ndarray]] = [None] * len(self.roots)

    def get(self, key: str) -> Optional[np.ndarray]:
        hit = self.index.get(key)
        if hit is None:
            return None
        j, i = hit
        if self._arr[j] is None:  # opened lazily so each dataloader worker gets its own mmap
            self._arr[j] = np.load(os.path.join(self.roots[j], "teacher_probs.npy"), mmap_mode="r")
        return np.asarray(self._arr[j][i], dtype=np.float32)

    def for_row(self, row: "Row") -> Optional[np.ndarray]:
        """The distribution `row`'s target mixes in, or None."""
        t = self.get(row.key)
        if t is not None and self.agree_only and int(np.argmax(t)) != row.label:
            return None
        return t

    def coverage(self, rows: Sequence["Row"]) -> Dict[str, Tuple[int, int]]:
        """Per source, (rows whose target mixes in a teacher distribution, rows)."""
        out: Dict[str, List[int]] = {}
        for r in rows:
            c = out.setdefault(r.source, [0, 0])
            c[0] += self.for_row(r) is not None if self.agree_only else r.key in self.index
            c[1] += 1
        self._arr = [None] * len(self.roots)    # unopened again: dataloader workers open their own
        return {s: (a, b) for s, (a, b) in out.items()}


# ------------------------------------------------------------------------------------ dataset

def make_image_transform(image_size: int, mean, std, augment: bool = False):
    from torchvision.transforms import v2

    ops = [v2.ToImage(), v2.Resize((image_size, image_size), antialias=True)]
    if augment:
        ops.append(v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2))
    ops += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)]
    return v2.Compose(ops)


def target_distribution(label: int, teacher: Optional[np.ndarray] = None, alpha: float = 0.5) -> np.ndarray:
    """One-hot on `label`, or `(1 - alpha) * one-hot + alpha * teacher` when teacher probabilities are given."""
    t = np.zeros(NUM_ACTIONS, dtype=np.float32)
    t[label] = 1.0
    if teacher is not None:
        t = (1.0 - alpha) * t + alpha * teacher / max(float(teacher.sum()), 1e-9)
    return t


def frames_key(frames) -> str:
    """Where a sample keeps what `load_frames` returned: decoded images or stored features."""
    return "feats" if isinstance(frames, dict) else "pixels"


def load_frames(root, prefix: str, n_frames: int, transform, num_frames: int = NUM_FRAMES, flip: bool = False):
    """`(pixels [k, 3, H, W], slots)` of the frames NaVILA's rule picks after `n_frames` frames; black padding left out.
    With a `lightnav.features.FeatureStore` as `root`, the first item is the stored features of those frames
    ({"grid", "pooled"}) and no image is decoded."""
    if hasattr(root, "frames"):
        picked = [(slot, frame) for slot, frame in enumerate(frame_slots(n_frames, num_frames)) if frame >= 0]
        return root.frames(prefix, [f for _, f in picked], flip), [s for s, _ in picked]
    images, slots = [], []
    for slot, frame in enumerate(frame_slots(n_frames, num_frames)):
        if frame < 0:
            continue
        img = Image.open(os.path.join(root, "%sframe_%d.jpg" % (prefix, frame))).convert("RGB")
        if flip:
            img = ImageOps.mirror(img)
        images.append(transform(img))
        slots.append(slot)
    return torch.stack(images), slots


class NavDataset(Dataset):
    """Decision samples: up to 8 frames (black padding left out), the text half of the sequence, a target."""

    def __init__(self, rows: Sequence[Row], image_roots: Dict[str, str], tok, cfg, augment: bool = False,
                 mirror_prob: float = 0.0, teacher: Optional[TeacherStore] = None, alpha: float = 0.5,
                 negative: Optional[Callable[[Row, random.Random], Optional[str]]] = None,
                 negative_prob: float = 0.0, poses: Optional[Dict[str, np.ndarray]] = None,
                 signals: Optional[Dict[str, Tuple[float, int, float]]] = None):
        """`negative(row, rng)`, when given, returns another path's instruction; with probability `negative_prob`
        a sample also carries it ("neg_ids", "neg_markers") for the instruction contrast loss of scripts/train.py.
        `poses` (`episode_poses`), when given, makes each sample carry its frames' poses relative to the current
        one ("poses" [k, lightnav.pose.FEATURES]). `signals` (lightnav.tasks.dagger_signals) gives rows a loss
        weight ("weight"), an answer the margin loss pushes below the label ("avoid", -1 for none) and the weight of
        that margin ("margin")."""
        from laya.train import to_internal

        self.rows, self.image_roots, self.tok, self.cfg = list(rows), image_roots, tok, cfg
        self.mirror_prob, self.teacher, self.alpha = mirror_prob, teacher, alpha
        self.negative, self.negative_prob, self.poses = negative, negative_prob, poses
        self.signals = signals or {}
        self.transform = make_image_transform(cfg.image_size, cfg.image_mean, cfg.image_std, augment)
        self.question = to_internal("action", QUESTION)

    def __len__(self):
        return len(self.rows)

    def encode_text(self, instruction: str):
        """`(ids, markers)` of `[CLS] question [SEP] [MASK] option ... [SEP] state [SEP]`, without any image."""
        return encode_text(self.tok, self.question, instruction, self.cfg.text_max_len, self.cfg.head_max_len)

    def view(self, r: Row, flip: bool = False) -> Dict:
        """What the robot sees at row `r`: its frames (images or stored features), their slots and, with `poses`,
        their poses relative to the current frame; left-right mirrored when `flip`."""
        frames, slots = load_frames(self.image_roots[r.source], r.prefix, r.n_frames, self.transform,
                                    self.cfg.num_frames, flip)
        out = {frames_key(frames): frames, "slots": slots}
        if self.poses is not None:
            from .pose import mirrored, relative

            walk = self.poses["%s:%s" % (r.source, r.episode)]
            p = walk[[f for f in frame_slots(r.n_frames, self.cfg.num_frames) if f >= 0]]
            if flip:
                p = mirrored(p)
            out["poses"] = relative(p, p[-1])
        return out

    def __getitem__(self, i):
        r = self.rows[i]
        instruction, label, flip = r.instruction, r.label, False
        teacher = self.teacher.for_row(r) if self.teacher is not None else None
        if self.mirror_prob > 0 and random.random() < self.mirror_prob:
            mirrored = mirror_instruction(instruction)
            if mirrored is not None:
                instruction, label, flip = mirrored, MIRROR[label], True
                if teacher is not None:
                    teacher = teacher[MIRROR]
        ids, markers = self.encode_text(instruction)
        out = {"ids": ids, "markers": markers, **self.view(r, flip),
               "target": target_distribution(label, teacher, self.alpha), "label": label, "key": r.key,
               "mirrored": flip}
        if r.key in self.signals:
            weight, avoid, margin = self.signals[r.key]
            out["weight"], out["margin"] = weight, margin
            out["avoid"] = MIRROR[avoid] if flip and avoid >= 0 else avoid
        if self.negative is not None and self.negative_prob > 0 and random.random() < self.negative_prob:
            rng = random.Random(random.getrandbits(64))
            neg = self.negative(r, rng)
            if neg is not None:
                if flip:                                  # the scene is mirrored; so is the other instruction
                    neg = mirror_instruction(neg) or neg
                out["neg_ids"], out["neg_markers"] = self.encode_text(neg)
        return out


def encode_text(tok, question: Dict, instruction: str, max_len: int, head_max_len: int):
    """The text half of a sample in Laya's layout. The instruction goes into the state, cleaned as NaVILA does."""
    from laya.common import build_sequence

    ids, markers = build_sequence(tok, {"instruction": clean_instruction(instruction)}, question,
                                  max_len=max_len, head_max_len=head_max_len)
    if len(markers) != NUM_ACTIONS:
        raise ValueError("only %d of %d option markers fit in max_len=%d" % (len(markers), NUM_ACTIONS, max_len))
    return ids, markers


def dropped_instruction_tokens(tok, question: Dict, instruction: str, max_len: int, head_max_len: int) -> int:
    """How many tokens of the state (the instruction) `max_len` cuts off; 0 when it fits."""
    from laya.common import build_sequence

    _, _, stats = build_sequence(tok, {"instruction": clean_instruction(instruction)}, question, max_len=max_len,
                                 head_max_len=head_max_len, return_truncation_stats=True)
    return stats["state_tokens_dropped"]


def collate(batch: Sequence[Dict], pad_id: int) -> Dict:
    n, length = len(batch), max(len(b["ids"]) for b in batch)
    ids = torch.full((n, length), pad_id, dtype=torch.long)
    text_len = torch.zeros(n, dtype=torch.long)
    for i, b in enumerate(batch):
        ids[i, :len(b["ids"])] = torch.tensor(b["ids"], dtype=torch.long)
        text_len[i] = len(b["ids"])
    # Every task has at most NUM_ACTIONS options; shorter option lists (the matching task's 2) are padded with -1
    # and masked out, so logits and targets are always [B, NUM_ACTIONS].
    marker_pos = torch.full((n, NUM_ACTIONS), -1, dtype=torch.long)
    for i, b in enumerate(batch):
        marker_pos[i, :len(b["markers"])] = torch.tensor(b["markers"], dtype=torch.long)
    out = {
        "input_ids": ids,
        "text_len": text_len,
        "marker_pos": marker_pos,
        "marker_mask": marker_pos >= 0,
        "frame_owner": torch.tensor([i for i, b in enumerate(batch) for _ in b["slots"]], dtype=torch.long),
        "frame_slot": torch.tensor([s for b in batch for s in b["slots"]], dtype=torch.long),
    }
    if any("poses" in b for b in batch):
        from .pose import unknown

        out["frame_pose"] = torch.from_numpy(np.concatenate([b["poses"] if "poses" in b else unknown(len(b["slots"]))
                                                             for b in batch]))
    if "feats" in batch[0]:
        out["feats"] = {k: torch.cat([b["feats"][k] for b in batch]) for k in batch[0]["feats"]}
    else:
        out["pixels"] = torch.cat([b["pixels"] for b in batch])
    if any("tag_override" in b for b in batch):
        # stand-in tag words (vocabulary indices) for some rows; -1 = the row's own tags
        k = max(len(b.get("tag_override", ())) for b in batch)
        out["tag_override"] = torch.full((n, k), -1, dtype=torch.long)
        for i, b in enumerate(batch):
            if "tag_override" in b:
                out["tag_override"][i, :len(b["tag_override"])] = torch.tensor(b["tag_override"], dtype=torch.long)
    neg = [i for i, b in enumerate(batch) if "neg_ids" in b]
    if neg:
        # the same samples with another path's instruction, for the rows in neg_rows (same frames)
        m = max(len(batch[i]["neg_ids"]) for i in neg)
        out["neg_input_ids"] = torch.full((len(neg), m), pad_id, dtype=torch.long)
        out["neg_text_len"] = torch.zeros(len(neg), dtype=torch.long)
        out["neg_marker_pos"] = torch.full((len(neg), NUM_ACTIONS), -1, dtype=torch.long)
        for j, i in enumerate(neg):
            out["neg_input_ids"][j, :len(batch[i]["neg_ids"])] = torch.tensor(batch[i]["neg_ids"], dtype=torch.long)
            out["neg_text_len"][j] = len(batch[i]["neg_ids"])
            out["neg_marker_pos"][j, :len(batch[i]["neg_markers"])] = torch.tensor(batch[i]["neg_markers"],
                                                                                 dtype=torch.long)
        out["neg_rows"] = torch.tensor(neg, dtype=torch.long)
    if "target" in batch[0]:
        out["target"] = torch.from_numpy(np.stack([b["target"] for b in batch]))
        out["label"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        out["keys"] = [b["key"] for b in batch]
        out["task"] = [b.get("task", "nav") for b in batch]
        out["weight"] = torch.tensor([b.get("weight", 1.0) for b in batch], dtype=torch.float32)
        out["avoid"] = torch.tensor([b.get("avoid", -1) for b in batch], dtype=torch.long)
        out["margin"] = torch.tensor([b.get("margin", 0.0) for b in batch], dtype=torch.float32)
    return out
