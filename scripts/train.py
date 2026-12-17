"""Train the Laya-native student on NaVILA annotations (one GPU). Re-running with the same --out resumes.

Example (this PC, the local R2R sample):
    env/bin/python scripts/train.py --out runs/smoke --r2r_frames data/NaVILA-Dataset/R2R/train_sample \
        --only_available --batch 2 --grad_accum 4 --max_steps 200
"""
import argparse
import json
import math
import os
import shutil
import sys
import time
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lightnav import data as D                                   # noqa: E402
from lightnav import tasks as T                                  # noqa: E402
from lightnav.metrics import summarize                           # noqa: E402
from lightnav.questions import STOP                             # noqa: E402
from lightnav.model import LayaNativeConfig, build, checkpoint_config, init_from, save   # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = os.path.join(ROOT, "data", "NaVILA-Dataset")
    p.add_argument("--out", required=True)
    p.add_argument("--r2r_ann", default=os.path.join(data, "R2R", "annotations.json"))
    p.add_argument("--r2r_frames", default=os.path.join(data, "R2R", "train"))
    p.add_argument("--rxr_ann", default=None, help="RxR annotations.json; left out when not given")
    p.add_argument("--rxr_frames", default=os.path.join(data, "RxR", "train"))
    p.add_argument("--only_available", action="store_true", help="keep only episodes whose frame folder exists")
    p.add_argument("--dedupe", action="store_true",
                   help="one row per sample: drop the copies that NaVILA's annotations and the DAgger rounds hold for "
                        "balance (stop x3 in R2R and DAgger, x5 in RxR; 30 / 45 degree turns x2)")
    p.add_argument("--features", default=None,
                   help="folder of stored frame features (scripts/cache_features.py) read instead of the images: the "
                        "vision encoder is not run, so it needs --freeze_vision and --grids that divide the stored "
                        "grid. No colour jitter in this mode.")
    p.add_argument("--extra", nargs="+", action="append", default=[], metavar="NAME ANN [FRAMES]",
                   help="more training samples in NaVILA's format, e.g. a DAgger round (scripts/collect_dagger.py): "
                        "a source name, its annotations.json and, without --features, its frame folder. All of it "
                        "is training data: no part in the validation split or in the matching task. Repeatable.")
    p.add_argument("--init", default=None,
                   help="start from the weights of this checkpoint folder (runs/D/last) with a new optimizer. "
                        "--tags, the past-frame grid and --encoder must be the checkpoint's; the current-frame grid "
                        "and --vision_encoder (same feature size) may differ (lightnav.model.init_from)")
    p.add_argument("--vision_encoder", default=None,
                   help="SigLIP2 vision encoder, e.g. google/siglip2-base-patch16-256 (16 x 16 patches, so --grids 4 "
                        "works). Default: the encoder of --features, else of --init, else "
                        "google/siglip2-base-patch16-224")
    p.add_argument("--split", default=None, help="validation split file; made at <out>/split.json when missing")
    p.add_argument("--r2r_scenes", default=None, help="VLN-CE train.json.gz, for a scene-level split of R2R")
    p.add_argument("--rxr_scenes", default=None, help="RxR rxr_train_guide.jsonl.gz, for a scene-level split of RxR")
    p.add_argument("--val_frac", type=float, default=0.05)
    p.add_argument("--laya", default="english", help="Laya checkpoint to start from; 'none' to use --encoder")
    p.add_argument("--encoder", default="answerdotai/ModernBERT-large")
    p.add_argument("--mirror", type=float, default=0.0, help="probability of a left-right mirrored sample")
    p.add_argument("--tags", type=int, nargs=2, default=(0, 0), metavar=("CURRENT", "PAST"),
                   help="landmark tags named by SigLIP2 for the current frame and for each past frame "
                        "(lightnav.model, design B 7.2.3); 0 0 = none")
    p.add_argument("--grids", type=int, nargs=2, default=(0, 7), metavar=("CURRENT", "PAST"),
                   help="image tokens per frame as a grid side: current frame (0 = all 14 x 14 patches) and each "
                        "past frame. Few tokens let the encoder learn to read the text (design B 7.2.3)")
    p.add_argument("--pose", action="store_true",
                   help="each frame's pose relative to the current one, by dead reckoning of the actions "
                        "(lightnav.pose, design_C_review.md 5.11); a DAgger round (--extra) needs its episodes.jsonl")
    p.add_argument("--freeze_vision", action="store_true",
                   help="keep the vision encoder as SigLIP2 made it (tags stay aligned with its text table)")
    p.add_argument("--teacher", nargs="+", default=None,
                   help="folder(s) with keys.txt and teacher_probs.npy (scripts/extract_teacher_probs.py), read "
                        "together: e.g. runs/teacher (R2R / RxR) and runs/teacher_dagger2 (a DAgger round's states)")
    p.add_argument("--alpha", type=float, default=0.5, help="weight of the teacher distribution in the target")
    p.add_argument("--teacher_agree_only", action="store_true",
                   help="mix the teacher in only where its first choice is the label (lightnav.data.TeacherStore)")
    p.add_argument("--match_frac", type=float, default=0.0,
                   help="share of instruction-route matching samples in training (design B 4.1 (A)); 0 = none")
    p.add_argument("--match_swap", type=float, default=0.6, help="share of landmark swaps among matching negatives")
    p.add_argument("--progress", default=None,
                   help="folder of scripts/progress_labels.py's <source>.json: also ask the progress question (how much "
                        "of the instruction is done, 5 options; docs/plan_v2/3_progress_stop.md) on the rows it covers")
    p.add_argument("--progress_frac", type=float, default=0.15, help="share of progress samples in training")
    p.add_argument("--match_synth", type=float, default=0.0,
                   help="with tags: share of matching samples with separable stand-in tags (design B 7.2.3)")
    p.add_argument("--warm_steps", type=int, default=0,
                   help="with tags: first optimizer steps on separable matching samples only (design B 7.2.3)")
    p.add_argument("--tag_stats_frames", type=int, default=4000,
                   help="training frames that set the tag score statistics")
    p.add_argument("--contrast", type=float, default=0.0,
                   help="weight of the instruction contrast loss: the label must be more likely with the sample's "
                        "own instruction than with another path's, by --contrast_margin nats; 0 = off")
    p.add_argument("--contrast_margin", type=float, default=0.5)
    p.add_argument("--contrast_prob", type=float, default=0.5,
                   help="share of navigation samples that also run with another path's instruction")
    p.add_argument("--stop_weight", type=float, default=1.0, help="loss weight of the rows whose label is stop")
    p.add_argument("--false_stop_weight", type=float, default=1.0,
                   help="loss weight of the DAgger rows where the student stopped more than 3 m from the goal and the "
                        "expert moved on (lightnav.tasks.disagreements; distances of rounds 1-2 from --progress or "
                        "--distances)")
    p.add_argument("--stop_margin", type=float, default=0.0,
                   help="weight of a margin loss on the DAgger rows where the student got stopping wrong (overshoot: "
                        "the expert stops; false stop: see above): the label must beat the student's answer by "
                        "--margin_nats; 0 = off")
    p.add_argument("--turn_margin", type=float, default=0.0,
                   help="weight of the same margin loss on the DAgger rows where the student's answer would leave the "
                        "agent facing the expert's waypoint at least --turn_degrees worse than the expert's answer "
                        "(going straight where the expert turns, or turning the wrong way; needs a round collected "
                        "with --what_if); 0 = off")
    p.add_argument("--turn_degrees", type=float, default=30.0)
    p.add_argument("--margin_nats", type=float, default=1.0)
    p.add_argument("--distances", default=None,
                   help="folder of scripts/progress_labels.py's <source>.json for the false stops without asking the "
                        "progress question (default: --progress)")
    p.add_argument("--loss", choices=("rlcd", "soft-ce"), default="rlcd")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max_steps", type=int, default=None, help="optimizer steps; overrides --epochs")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--encoder_lr", type=float, default=2.5e-5)
    p.add_argument("--head_lr", type=float, default=1e-4)
    p.add_argument("--vision_lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--sigma", type=float, nargs=2, default=(0.4, 0.1), help="rlcd noise at the start and the end")
    p.add_argument("--grad_checkpointing", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--val_max", type=int, default=5000, help="validation samples per evaluation")
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--keep_every", type=int, default=0,
                   help="also keep the model every this many steps in <out>/step_<n> (0: only <out>/last)")
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def available(rows, frames):
    """The rows of episodes whose every frame is on disk (a folder of images) or stored (a FeatureStore)."""
    need = {}
    for r in rows:
        need[r.prefix] = max(need.get(r.prefix, 0), r.n_frames)
    if hasattr(frames, "has"):
        have = {p for p, n in need.items() if frames.has(p, n)}
    else:
        have = {p for p, n in need.items() if os.path.isdir(os.path.join(frames, p))
                and {"frame_%d.jpg" % i for i in range(n)} <= set(os.listdir(os.path.join(frames, p)))}
    return [r for r in rows if r.prefix in have]


def load_data(args):
    """`(train rows with NaVILA's copies unless --dedupe, unique validation rows, image roots)`. The rows of --extra
    sources come last in the training rows."""
    sources = [("r2r", args.r2r_ann, args.r2r_frames, args.r2r_scenes)]
    if args.rxr_ann:
        sources.append(("rxr", args.rxr_ann, args.rxr_frames, args.rxr_scenes))
    rows, roots, scenes = [], {}, {}
    for name, ann, frames, scene_file in sources:
        part = D.load_rows(ann, name, dedupe=args.dedupe)
        if args.features:
            from lightnav.features import FeatureStore
            frames = FeatureStore(args.features, name)
        if args.only_available:
            part = available(part, frames)
        rows += part
        roots[name] = frames
        if not scene_file:
            scenes[name] = None
        elif name == "rxr":
            scenes[name] = D.rxr_episode_scenes(scene_file, part)
        else:
            scenes[name] = D.episode_scenes(scene_file)
        print("%s: %d rows, %d episodes" % (name, len(part), len({r.episode for r in part})), flush=True)
    split = args.split or os.path.join(args.out, "split.json")
    if not os.path.exists(split):
        episodes = {name: [r.episode for r in rows if r.source == name] for name in roots}
        val, held = D.make_val_split(episodes, scenes, args.val_frac, args.seed)
        mode = {name: "scene" if scenes[name] else "episode" for name in roots}
        D.save_split(split, val, json.dumps(mode), held)
        print("wrote %s (%s, held-out scenes: %s)" % (split, mode, sorted(held) if held else "-"), flush=True)
    train, held = D.split_rows(rows, D.load_split(split))
    unique = list({r.key: r for r in held}.values())
    for name, ann, *frames in args.extra:
        if name in roots or len(frames) != (0 if args.features else 1):
            raise SystemExit("--extra %s: a new source name, annotations.json and%s a frame folder"
                             % (name, " (with --features) not" if args.features else ""))
        part = D.load_rows(ann, name, dedupe=args.dedupe)
        if args.features:
            from lightnav.features import FeatureStore
            roots[name] = FeatureStore(args.features, name)
        else:
            roots[name] = frames[0]
        if args.only_available:
            part = available(part, roots[name])
        print("%s (extra, training only): %d rows, %d episodes" % (name, len(part), len({r.episode for r in part})),
              flush=True)
        train += part
    return train, unique, roots


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    labels, probs, kinds = [], [], []
    for batch in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(to_device(batch, device))
        probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
        labels.append(batch["label"].numpy())
        kinds += [k.rsplit(":", 1)[-1] for k in batch["keys"]]
    model.train()
    return np.concatenate(labels), np.concatenate(probs), kinds


def evaluate(model, loaders, device):
    """Navigation metrics; with the shuffled-instruction loader, how often the answer stays the same when the
    instruction is another sample's (near 1 = the instruction is not read, design B 7.2.1); matching accuracy;
    progress accuracy and its confusion table."""
    labels, probs, _ = predict(model, loaders["nav"], device)
    out = {"val": summarize(labels, probs)}
    if "nav_shuffled_text" in loaders:
        _, shuf, _ = predict(model, loaders["nav_shuffled_text"], device)
        p, q = np.clip(probs, 1e-9, 1), np.clip(shuf, 1e-9, 1)
        out["val"]["text_same"] = float((probs.argmax(-1) == shuf.argmax(-1)).mean())
        out["val"]["text_kl"] = float((p * (np.log(p) - np.log(q))).sum(-1).mean())
    if "match" in loaders:
        _, mprobs, kinds = predict(model, loaders["match"], device)
        out["val_match"] = T.match_metrics(kinds, mprobs)
    if "progress" in loaders:
        plabels, pprobs, _ = predict(model, loaders["progress"], device)
        out["val_progress"] = T.progress_metrics(plabels, pprobs)
    return out


def shuffled_text(rows):
    """The same samples with the instruction of the sample half the list away (another episode)."""
    rows = list(rows)
    k = len(rows) // 2
    return [r._replace(instruction=rows[(i + k) % len(rows)].instruction) for i, r in enumerate(rows)]


def weighted_loss(logits, target, mask, qtype, weight, sigma=None):
    """laya.train's rlcd_loss (or soft_ce_loss when `sigma` is None) with a weight per row; all weights 1 give the
    same value."""
    from laya.train import _MASKED, proper_reward

    logp = torch.log_softmax(logits.masked_fill(~mask, _MASKED), -1)
    per_row = -(target * logp * mask).sum(-1)
    if sigma is not None:
        fmask, samples = mask.float(), 4
        k = mask.sum(-1, keepdim=True).float()
        eps = torch.randn((samples,) + logits.shape, device=logits.device) * sigma * fmask
        eps = (eps - eps.sum(-1, keepdim=True) / k) * fmask
        z = logits.detach().unsqueeze(0) + eps
        q = torch.softmax(z.masked_fill(~mask, _MASKED), -1)
        with torch.no_grad():
            r = proper_reward(q, target.unsqueeze(0), qtype, fmask, w_sph=0.75, w_rps=1.0)
            adv = r - r.mean(0, keepdim=True)
            adv = adv / (adv.std() + 1e-6)
        logq = -(((z - logits.unsqueeze(0)) ** 2) * fmask).sum(-1) / (2 * sigma ** 2)
        per_row = per_row - (adv * logq).mean(0)
    return (per_row * weight.to(per_row.dtype)).mean()


def margin_loss(logits, mask, label, avoid, weight, nats):
    """On the rows with an answer to avoid (>= 0): weight * max(0, nats - (log p(label) - log p(avoid))), summed and
    divided by the batch size."""
    from laya.train import _MASKED

    rows = (avoid >= 0).nonzero(as_tuple=True)[0]
    if not len(rows):
        return logits.sum() * 0
    logp = torch.log_softmax(logits[rows].float().masked_fill(~mask[rows], _MASKED), -1)
    gap = (logp.gather(1, label[rows, None]) - logp.gather(1, avoid[rows, None]))[:, 0]
    return (weight[rows].float() * torch.relu(nats - gap)).sum() / len(logits)


def contrast_loss(model, batch, feats, logits, margin):
    """Hinge on log p(target | own instruction) - log p(target | another path's instruction) for the rows in
    batch["neg_rows"] (same frames, so the vision features are reused). Returns (loss, mean gap)."""
    rows = batch["neg_rows"]
    owner = batch["frame_owner"]
    keep = torch.isin(owner, rows)
    remap = torch.full((logits.size(0),), -1, dtype=torch.long, device=owner.device)
    remap[rows] = torch.arange(len(rows), device=owner.device)
    neg = {"input_ids": batch["neg_input_ids"], "text_len": batch["neg_text_len"],
           "marker_pos": batch["neg_marker_pos"], "marker_mask": batch["neg_marker_pos"] >= 0,
           "frame_owner": remap[owner[keep]], "frame_slot": batch["frame_slot"][keep]}
    if "frame_pose" in batch:
        neg["frame_pose"] = batch["frame_pose"][keep]
    neg_logits = model(neg, feats={k: v[keep] for k, v in feats.items()} if isinstance(feats, dict) else feats[keep])
    target = batch["target"][rows]
    lp_own = (target * torch.log_softmax(logits[rows], -1)).sum(-1)
    lp_neg = (target * torch.log_softmax(neg_logits, -1)).sum(-1)
    gap = lp_own - lp_neg
    return torch.relu(margin - gap).mean(), float(gap.detach().mean())


def to_device(batch, device):
    move = lambda v: v.to(device, non_blocking=True) if torch.is_tensor(v) else v      # noqa: E731
    return {k: {n: move(x) for n, x in v.items()} if isinstance(v, dict) else move(v) for k, v in batch.items()}


@torch.no_grad()
def set_tag_stats(model, rows, roots, cfg, n, device, seed):
    """Tag score statistics (mean and spread per phrase) from `n` random training frames."""
    rng = np.random.default_rng(seed)
    eps = list({(r.source, r.prefix): r for r in rows}.values())
    transform = D.make_image_transform(cfg.image_size, cfg.image_mean, cfg.image_std)
    from PIL import Image
    picks = [eps[i] for i in rng.integers(len(eps), size=n)]
    cos, chunk = [], []
    model.eval()
    if hasattr(roots[picks[0].source], "frames"):          # stored features: the pooled embeddings are on disk
        pooled = torch.cat([roots[r.source].frames(r.prefix, [int(rng.integers(r.n_frames))])["pooled"]
                            for r in picks])
        cos, picks = [model.tag_scores_pooled(pooled.to(device), normalise=False).float()], []
    for k, r in enumerate(picks):
        f = int(rng.integers(r.n_frames))
        with Image.open(os.path.join(roots[r.source], r.frame(f))) as im:
            chunk.append(transform(im.convert("RGB")))
        if len(chunk) == 64 or k + 1 == len(picks):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                feats = model.encode_frames(torch.stack(chunk).to(device))
                cos.append(model.tag_scores(feats, normalise=False).float())
            chunk = []
    model.train()
    cos = torch.cat(cos)
    model.set_tag_stats(cos)
    top = torch.bincount(((cos - model.tag_mu) / model.tag_sd).topk(5, dim=-1).indices.flatten(),
                         minlength=cos.size(1)).argsort(descending=True)[:8].tolist()
    print("tag statistics from %d frames; most frequent tags: %s"
          % (len(cos), ", ".join(cfg.tag_vocab[i] for i in top)), flush=True)


def save_state(args, model, tok, opt, step):
    tmp, last = os.path.join(args.out, "last.tmp"), os.path.join(args.out, "last")
    shutil.rmtree(tmp, ignore_errors=True)
    save(model, tok, tmp)
    torch.save({"step": step, "optimizer": opt.state_dict()}, os.path.join(tmp, "train_state.pt"))
    shutil.rmtree(last, ignore_errors=True)
    os.replace(tmp, last)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = None
    if args.features:
        with open(os.path.join(args.features, "meta.json")) as f:
            meta = json.load(f)
    vision_name = (args.vision_encoder or (meta and meta["vision_encoder"])
                   or (args.init and checkpoint_config(args.init)["vision_encoder"]) or LayaNativeConfig.vision_encoder)
    cfg = LayaNativeConfig(laya=None if args.laya == "none" else args.laya, encoder=args.encoder,
                           vision_encoder=vision_name, tags_current=args.tags[0], tags_history=args.tags[1],
                           cur_grid=args.grids[0], hist_grid=args.grids[1], pose=args.pose)
    model, tok = build(cfg)
    print("vision encoder %s (%d px)" % (cfg.vision_encoder, cfg.image_size), flush=True)
    new_vision = False
    if args.init:
        new_vision = checkpoint_config(args.init)["vision_encoder"] != cfg.vision_encoder
        notes = init_from(model, args.init)
        print("weights from %s%s" % (args.init, "".join("\n  " + n for n in notes)), flush=True)
    if args.features:
        g = meta["grid"]
        if not args.freeze_vision:
            raise SystemExit("--features needs --freeze_vision: stored features are the frozen encoder's")
        if meta["vision_encoder"] != cfg.vision_encoder or not cfg.cur_grid or g % cfg.cur_grid or g % cfg.hist_grid:
            raise SystemExit("--features %s holds %s at a %d x %d grid; the model wants %s with --grids %d %d"
                             % (args.features, meta["vision_encoder"], g, g, cfg.vision_encoder, cfg.cur_grid,
                                cfg.hist_grid))
    model.set_stage("nav")
    if args.freeze_vision:
        for q in model.vision.parameters():
            q.requires_grad_(False)
    if args.grad_checkpointing:
        model.dm.encoder.gradient_checkpointing_enable()
        model.dm.head_checkpointing = True
    model.to(device).train()
    print("parameters: %.1fM (%.1fM trained)%s" % (
        sum(p.numel() for p in model.parameters()) / 1e6,
        sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6,
        ", tags: %d current, %d per past frame, %d phrases" % (cfg.tags_current, cfg.tags_history, len(cfg.tag_vocab))
        if model.tagging else ""), flush=True)

    train_rows, val_rows, roots = load_data(args)
    teacher = D.TeacherStore(args.teacher, agree_only=args.teacher_agree_only) if args.teacher else None
    if teacher is not None:
        print("teacher distributions (alpha %.2f%s): %s" % (
            args.alpha, ", only where its first choice is the label" if args.teacher_agree_only else "", ", ".join(
            "%s %d of %d rows" % (s, a, b) for s, (a, b) in teacher.coverage(train_rows).items())), flush=True)
    # --extra sources (DAgger rollouts) are other walks of R2R's episodes: no routes of their own for the matching
    # task, and the other instruction of the contrast loss comes from R2R's
    extra = {e[0] for e in args.extra}
    base_rows = [r for r in train_rows if r.source not in extra]
    negative = (T.OtherInstruction(T.routes_from_rows(base_rows), alias={n: "r2r" for n in extra})
                if args.contrast > 0 else None)
    poses = None
    if cfg.pose:
        # a DAgger round's answers are the expert's, not the actions that ran: its poses come from its rollouts
        poses = D.episode_poses([r for r in train_rows + val_rows if r.source not in extra])
        for name, ann, *_ in args.extra:
            rollouts = os.path.join(os.path.dirname(ann), "episodes.jsonl")
            if not os.path.exists(rollouts):
                raise SystemExit("--pose with --extra %s needs %s (scripts/collect_dagger.py's rollouts, in "
                                 "dagger<n>.tar from round 2 on)" % (name, rollouts))
            poses.update(D.rollout_poses(rollouts, name))
        short = [r.key for r in train_rows + val_rows
                 if len(poses.get("%s:%s" % (r.source, r.episode), ())) < r.n_frames]
        if short:
            raise SystemExit("no pose for every frame of %d rows, e.g. %s" % (len(short), short[:3]))
        print("poses by dead reckoning for %d episodes" % len(poses), flush=True)
    signals = None
    if args.stop_weight != 1.0 or args.false_stop_weight != 1.0 or args.stop_margin > 0 or args.turn_margin > 0:
        folder = args.distances or args.progress
        table = T.load_progress(folder, [e[0] for e in args.extra]) if folder else None
        wrong = {}
        for name, ann, *_ in args.extra:
            wrong.update(T.disagreements(os.path.join(os.path.dirname(ann), "episodes.jsonl"), name, table,
                                         args.turn_degrees))
        signals = T.dagger_signals(train_rows, wrong, args.stop_weight, args.false_stop_weight, args.stop_margin,
                                   args.turn_margin)
        kinds = Counter(wrong[r.key][0] for r in train_rows if r.key in wrong)
        print("DAgger signals: stop rows x%.2f (%d), false stops x%.2f (%d), overshoots %d, missed turns %d "
              "(>= %.0f deg); margin stop %.2f, turn %.2f, %.2f nats%s" % (
                  args.stop_weight, sum(r.label == STOP for r in train_rows), args.false_stop_weight,
                  kinds["false_stop"], kinds["overshoot"], kinds["missed_turn"], args.turn_degrees, args.stop_margin,
                  args.turn_margin, args.margin_nats,
                  "" if table else "; no distances, so no false stops before round 3"), flush=True)
    train_set = D.NavDataset(train_rows, roots, tok, cfg, augment=True, mirror_prob=args.mirror,
                             teacher=teacher, alpha=args.alpha, negative=negative, negative_prob=args.contrast_prob,
                             poses=poses, signals=signals)
    match_val, aux = None, []
    if args.match_frac > 0:
        train_routes, val_routes = T.routes_from_rows(base_rows), T.routes_from_rows(val_rows)
        match_train = T.MatchDataset(train_routes, roots, tok, cfg, swap_frac=args.match_swap,
                                     synthetic=args.match_synth)
        aux.append((match_train, args.match_frac))
        if val_routes:
            match_val = T.MatchDataset(val_routes, roots, tok, cfg, fixed=True, swap_frac=args.match_swap)
        print("matching: %d train routes, %d validation routes" % (len(train_routes), len(val_routes)), flush=True)
    progress = None
    if args.progress:
        progress = T.load_progress(args.progress, sorted(roots))
        progress_train = T.ProgressDataset(train_rows, progress, train_set)
        if not len(progress_train):
            raise SystemExit("--progress %s: no training row has a distance" % args.progress)
        aux.append((progress_train, args.progress_frac))
        print("progress: %d episodes with distances, %d training rows (left out: %s), options %s" % (
            len(progress), len(progress_train), progress_train.left_out,
            dict(Counter(T.PROGRESS_KEYS[k] for k in progress_train.labels))), flush=True)
    train_set = T.Mixed(train_set, aux)
    if aux:
        print("auxiliary samples per epoch: %s" % ", ".join("%s %d" % (type(d).__name__, n) for d, n in train_set.parts),
              flush=True)
    # The same validation samples at every evaluation and in every run that shares the split file.
    val_rows = sorted(val_rows, key=lambda r: r.key)
    if len(val_rows) > args.val_max:
        val_rows = [val_rows[i] for i in sorted(np.random.default_rng(0).choice(len(val_rows), args.val_max, replace=False))]
    collate = lambda b: D.collate(b, tok.pad_token_id)                                   # noqa: E731
    warm_loader = None
    if model.tagging:
        if args.init and not new_vision:
            print("tag statistics kept from %s" % args.init, flush=True)       # the weights were trained with them
        else:
            set_tag_stats(model, train_rows, roots, cfg, args.tag_stats_frames, device, args.seed)
        if args.warm_steps > 0:
            warm_set = T.MatchDataset(T.routes_from_rows(base_rows), roots, tok, cfg, swap_frac=args.match_swap,
                                      synthetic=1.0)
            warm_loader = DataLoader(warm_set, batch_size=args.batch, shuffle=True, drop_last=True,
                                     collate_fn=collate, num_workers=args.workers, pin_memory=True)
    elif args.warm_steps or args.match_synth:
        raise SystemExit("--warm_steps and --match_synth need --tags")
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True, drop_last=True, collate_fn=collate,
                              num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    val_sets = {"nav": D.NavDataset(val_rows, roots, tok, cfg, poses=poses),
                "nav_shuffled_text": D.NavDataset(shuffled_text(val_rows), roots, tok, cfg, poses=poses)}
    if match_val is not None:
        val_sets["match"] = match_val
    if progress is not None:
        progress_val = T.ProgressDataset(val_rows, progress, val_sets["nav"])
        if len(progress_val):
            val_sets["progress"] = progress_val
        print("progress validation: %d of the %d validation rows" % (len(progress_val), len(val_rows)), flush=True)
    val_loaders = {k: DataLoader(v, batch_size=args.batch * 2, shuffle=False, collate_fn=collate,
                                 num_workers=min(args.workers, 4)) for k, v in val_sets.items()}
    steps_per_epoch = len(train_loader) // args.grad_accum
    total = args.max_steps or max(1, int(steps_per_epoch * args.epochs))
    print("train %d rows, val %d unique samples, %d optimizer steps (%d per epoch)"
          % (len(train_rows), len(val_rows), total, steps_per_epoch), flush=True)
    with open(os.path.join(args.out, "run.json"), "w") as f:   # read by scripts/server/status.sh
        json.dump({"total_steps": total, "steps_per_epoch": steps_per_epoch, "train_rows": len(train_rows),
                   "val_samples": len(val_rows), "args": vars(args)}, f, indent=2)

    opt = torch.optim.AdamW(model.param_groups(args.encoder_lr, args.head_lr, args.vision_lr),
                            weight_decay=args.weight_decay)
    base_lrs = [g["lr"] for g in opt.param_groups]
    step = 0
    state_file = os.path.join(args.out, "last", "train_state.pt")
    if os.path.exists(state_file):
        from safetensors.torch import load_file
        model.load_state_dict(load_file(os.path.join(args.out, "last", "model.safetensors")), strict=True)
        state = torch.load(state_file, map_location="cpu")
        opt.load_state_dict(state["optimizer"])
        step = state["step"]
        print("resumed from step %d" % step, flush=True)

    from laya.train import rlcd_loss, soft_ce_loss
    qtype = torch.zeros(args.batch, dtype=torch.long, device=device)     # every task is a choice question
    params = [p for g in opt.param_groups for p in g["params"]]
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    running, seen, started = 0.0, 0, time.time()
    c_run = [0.0, 0.0, 0]          # contrast loss, gap (nats), batches
    opt.zero_grad(set_to_none=True)
    def batches():
        """Training batches; the separable warm-up first (until step reaches --warm_steps)."""
        while True:
            warm = warm_loader is not None and step < args.warm_steps
            for b in (warm_loader if warm else train_loader):
                yield b
                if warm and step >= args.warm_steps:
                    break

    if warm_loader is not None and step < args.warm_steps:
        print("separable matching warm-up until step %d" % args.warm_steps, flush=True)
    if step < total:
        for i, batch in enumerate(batches()):
            batch = to_device(batch, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                feats = batch["feats"] if "feats" in batch else model.encode_frames(batch["pixels"])
                logits = model(batch, feats=feats)
            mask = batch["marker_mask"]
            sigma = args.sigma[0] + (args.sigma[1] - args.sigma[0]) * step / max(1, total - 1)
            if signals is None:
                loss = (rlcd_loss(logits, batch["target"], mask, qtype, sigma) if args.loss == "rlcd"
                        else soft_ce_loss(logits, batch["target"], mask))
            else:
                loss = weighted_loss(logits, batch["target"], mask, qtype, batch["weight"],
                                     sigma if args.loss == "rlcd" else None)
                if args.stop_margin > 0 or args.turn_margin > 0:
                    loss = loss + margin_loss(logits, mask, batch["label"], batch["avoid"], batch["margin"],
                                              args.margin_nats)
            if args.contrast > 0 and "neg_rows" in batch:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    c_loss, c_gap = contrast_loss(model, batch, feats, logits, args.contrast_margin)
                loss = loss + args.contrast * c_loss
                c_run[0] += float(c_loss.detach())
                c_run[1] += c_gap
                c_run[2] += 1
            (loss / args.grad_accum).backward()
            running += float(-(batch["target"] * torch.log_softmax(logits.detach(), -1)).sum(-1).mean())
            seen += 1
            if (i + 1) % args.grad_accum:
                continue
            scale = min(1.0, (step + 1) / max(1, args.warmup)) * \
                (0.5 * (1 + math.cos(math.pi * min(1.0, step / total))) * 0.96 + 0.04)
            for g, lr in zip(opt.param_groups, base_lrs):
                g["lr"] = lr * scale
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                rate = (time.time() - started) / (seen / args.grad_accum)
                rec = {"step": step, "ce": running / seen, "lr_scale": scale, "sec_per_step": rate}
                if c_run[2]:
                    rec["contrast"], rec["contrast_gap"] = c_run[0] / c_run[2], c_run[1] / c_run[2]
                    c_run = [0.0, 0.0, 0]
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                running, seen, started = 0.0, 0, time.time()
            if val_rows and (step % args.eval_every == 0 or step == total):
                rec = {"step": step, **evaluate(model, val_loaders, device)}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                started = time.time()
            if step % args.save_every == 0 or step == total:
                save_state(args, model, tok, opt, step)
            if args.keep_every and step % args.keep_every == 0 and step < total:
                save(model, tok, os.path.join(args.out, "step_%d" % step))
            if step >= total:
                break
    print("done at step %d" % step, flush=True)


if __name__ == "__main__":
    main()
