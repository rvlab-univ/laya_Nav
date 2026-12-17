"""DAgger data (scripts/collect_dagger.py) as training samples: NaVILA's format, and training-only extra sources."""
import importlib.util
import json
import os
import random
import sys
from types import SimpleNamespace

import numpy as np

from lightnav import features as FS
from lightnav import tasks as T
from lightnav.data import NavDataset, collate, load_rows
from lightnav.questions import ANSWERS, KEYS, STOP
from test_features import EPISODES, student, write
from test_tasks import _train_module

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")


def _collector():
    sys.path.insert(0, SCRIPTS)
    spec = importlib.util.spec_from_file_location("lightnav_collect_dagger_test", os.path.join(SCRIPTS, "collect_dagger.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _decision(step, frames, label, student, by, strayed=False):
    return {"step": step, "frames": frames, "label": label, "student": student, "by": by,
            "run": label if by == "expert" else student, "strayed": strayed}


# another walk of episode 1: the student turned right 45 where the expert turns left 45, and the expert leads back
ROLLOUT = {"episode_id": "1", "scene": "s", "q": EPISODES["1"][0], "frames": 9, "end": "stop", "stops_not_run": 1,
           "final_distance": 0.4,
           "rows": [_decision(0, 1, KEYS.index("left 45"), KEYS.index("right 45"), "student"),
                    _decision(1, 4, KEYS.index("left 45"), KEYS.index("forward 75"), "expert", True),
                    _decision(2, 7, KEYS.index("left 30"), STOP, "student", True),
                    _decision(3, 9, STOP, STOP, "expert", True)]}


def test_rollouts_become_navila_annotations_with_navilas_copies(tmp_path):
    c = _collector()
    assert [c.copies(i) for i in range(len(KEYS))] == [3, 1, 1, 1, 1, 2, 2, 1, 2, 2]      # as in R2R's annotations
    rows = c.annotation_rows(ROLLOUT)
    assert len(rows) == 2 + 2 + 2 + 3
    assert rows[0] == {"video_id": "1-0", "q": ROLLOUT["q"], "a": ANSWERS[KEYS.index("left 45")],
                       "frames": ["1/frame_0.jpg"]}
    assert rows[-1]["a"] == ANSWERS[STOP] and rows[-1]["frames"][-1] == "1/frame_8.jpg" and len(rows[-1]["frames"]) == 9
    (tmp_path / "d.json").write_text(json.dumps(rows))
    loaded = load_rows(str(tmp_path / "d.json"), "dagger1", dedupe=True)
    assert [(r.step, r.n_frames, r.label) for r in loaded] == [(d["step"], d["frames"], d["label"]) for d in ROLLOUT["rows"]]
    assert len(c.annotation_rows(ROLLOUT, balance=False)) == 4

    s = c.summary([ROLLOUT])
    assert s["decisions"] == 4 and s["driven_by_student"] == 0.5 and s["decisions_off_path"] == 0.75
    assert s["student_agrees"] == 0.25 and s["student_agrees_kind"] == 0.25 and s["stops_not_run"] == 1
    assert s["ended_by_stop"] == 1.0 and s["ended_within_3m"] == 1.0 and abs(sum(s["labels"].values()) - 1) < 1e-6


def test_extra_sources_train_only_and_borrow_r2rs_other_instructions(tok, tmp_path):
    c, train = _collector(), _train_module()
    model = student(tok)
    rows, _, stored = write(tmp_path, model)
    store = stored["r2r"].root
    (tmp_path / "d.json").write_text(json.dumps(c.annotation_rows(ROLLOUT)))
    rng = np.random.default_rng(3)
    FS.save_episode(store, "dagger1", "1/", rng.normal(size=(2, 9, 5, 32)).astype(np.float16))
    (tmp_path / "split.json").write_text(json.dumps({"mode": "episode", "val_episodes": {"r2r": ["3"]}}))
    args = SimpleNamespace(r2r_ann=str(tmp_path / "a.json"), r2r_frames="-", rxr_ann=None, rxr_frames="-",
                           r2r_scenes=None, rxr_scenes=None, features=store, only_available=True,
                           split=str(tmp_path / "split.json"), out=str(tmp_path), val_frac=0.05, seed=0,
                           extra=[["dagger1", str(tmp_path / "d.json")]], dedupe=False)
    train_rows, val_rows, roots = train.load_data(args)
    assert {r.source for r in val_rows} == {"r2r"} and {r.episode for r in val_rows} == {"3"}
    extra = [r for r in train_rows if r.source == "dagger1"]
    assert len(extra) == 9 and train_rows[-9:] == extra
    assert {r.episode for r in train_rows if r.source == "r2r"} == {"1", "2"}
    args.dedupe = True                                                 # the balance copies dropped, in every source
    unique = train.load_data(args)[0]
    assert len(unique) == len({r.key for r in unique}) == len({r.key for r in train_rows}) < len(train_rows)
    args.dedupe = False

    base = [r for r in train_rows if r.source == "r2r"]
    assert T.OtherInstruction(T.routes_from_rows(base))(extra[0], random.Random(0)) is None
    other = T.OtherInstruction(T.routes_from_rows(base), alias={"dagger1": "r2r"})
    assert {other(extra[0], random.Random(k)) for k in range(8)} == {EPISODES["2"][0]}     # never episode 1's own

    ds = NavDataset(train_rows, roots, tok, model.cfg, negative=other, negative_prob=1.0)
    batch = collate([ds[len(ds) - 1], ds[0]], tok.pad_token_id)
    assert batch["keys"][0] == "dagger1:1-3" and batch["label"][0] == STOP and "neg_input_ids" in batch
    import torch
    with torch.no_grad():
        assert torch.isfinite(model(batch)).all()

    args.extra = [["r2r", str(tmp_path / "d.json")]]                  # a name that is taken
    try:
        train.load_data(args)
        raise AssertionError("an extra source named like a base source must be refused")
    except SystemExit:
        pass


def _world(labels, answers, sent=None):
    """A straight corridor to a goal 5 m ahead: an Env whose forward step moves 0.25 m, an expert with fixed labels and
    a student with fixed answers (the poses it is sent go to `sent`)."""

    class Sim:
        p = np.zeros(3)

        def get_agent_state(self):
            return SimpleNamespace(position=self.p.copy(), rotation=None)

        def set_agent_state(self, position, rotation, reset_sensors=True):
            self.p = np.asarray(position, dtype=float).copy()

        def get_agent(self, k):
            sim = self

            class Agent:
                def act(self, a):
                    if a == 1:
                        sim.p = sim.p + np.array([0.25, 0.0, 0.0])
                    return False
            return Agent()

        def geodesic_distance(self, a, b):
            return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))

    class Env:
        sim, episode_over = Sim(), False
        current_episode = SimpleNamespace(goals=[SimpleNamespace(position=np.array([5.0, 0.0, 0.0]))])

        def step(self, a):
            if a == 1:
                self.sim.p = self.sim.p + np.array([0.25, 0.0, 0.0])
            return {"rgb": np.zeros((4, 4, 3), np.uint8)}

    class Expert:
        strayed, i = False, 0
        targets = [np.array([5.0, 0.0, 0.0])]

        def __init__(self):
            self.labels = iter([KEYS.index(k) for k in labels])

        def label(self):
            return next(self.labels)

    said = iter(answers)

    def agent(q, frames, slots, episode_id, poses=None):
        if sent is not None:
            sent.append(np.asarray(poses))
        return ANSWERS[KEYS.index(next(said))], [], 0.0

    return Env(), Expert(), agent


def test_the_student_gets_the_poses_training_rebuilds_and_rows_carry_the_distance(tmp_path):
    """The poses a driving student is sent are the ones lightnav.data.rollout_poses gives its rows in training."""
    from lightnav.data import frame_slots, rollout_poses

    c = _collector()
    sent = []
    env, expert, agent = _world(["left 45", "forward 75", "stop"], ["right 45", "forward 75", "stop"], sent)
    rows, frames, end, _ = c.rollout(env, {"rgb": np.zeros((4, 4, 3), np.uint8)}, expert, agent, "q",
                                     c.schedule(0.0, None, 1), random.Random(0), str(tmp_path), 100)
    assert end == "stop" and frames == 7 and [d["run"] for d in rows] == [KEYS.index(k) for k in
                                                                         ("right 45", "forward 75", "stop")]
    assert [d["dist"] for d in rows] == [5.0, 5.0, 4.25] and rows[2]["pos"] == [0.75, 0.0, 0.0]
    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps({"episode_id": "e", "rows": rows}) + "\n")
    walk = rollout_poses(str(path), "dagger3")["dagger3:e"]
    for d, got in zip(rows, sent):
        assert np.allclose(got, walk[[f for f in frame_slots(d["frames"]) if f >= 0]])
    assert not np.allclose(sent[2][-1], 0)                     # the right turn and the walk reached the student


def test_the_adaptive_beta_lets_the_student_start_and_the_expert_take_over(tmp_path):
    """--alpha: beta = 1 - alpha^(t / T) after t low-level steps, so the first decision is always the student's and
    the expert's share grows with the steps; --beta keeps one probability throughout."""
    c = _collector()
    beta_at = c.schedule(None, 0.5, 4)
    assert [beta_at(t) for t in (0, 4, 8)] == [0.0, 0.5, 0.75]
    assert c.schedule(0.4, None, 4)(100) == 0.4

    # the expert runs from step 6 on: the student's right 45 and forward 75 (3 steps each), then the expert's left 30, stop
    env, expert, agent = _world(["left 45", "forward 75", "left 30", "stop"], ["right 45", "forward 75", "stop", "stop"])
    rows, frames, end, _ = c.rollout(env, {"rgb": np.zeros((4, 4, 3), np.uint8)}, expert, agent, "q",
                                     lambda t: 1.0 if t >= 6 else 0.0, random.Random(0), str(tmp_path), 100)
    assert [d["by"] for d in rows] == ["student", "student", "expert", "expert"]
    assert [d["beta"] for d in rows] == [0.0, 0.0, 1.0, 1.0] and end == "stop"
    assert [d["run"] for d in rows] == [KEYS.index(k) for k in ("right 45", "forward 75", "left 30", "stop")]


def test_off_the_path_the_expert_does_not_turn_back_to_a_waypoint_it_went_by():
    """Targets every 2 m along x. A student 0.8 m beside the second one, already 0.6 m past it, missed its 0.5 m radius:
    the expert aims at the third (turning back to touch the second would be a detour). Before the second it keeps it."""
    c = _collector()

    class Sim:
        p = np.zeros(3)

        def get_agent_state(self):
            return SimpleNamespace(position=self.p)

        def geodesic_distance(self, a, b):
            return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))

    expert = c.DaggerExpert.__new__(c.DaggerExpert)
    expert.sim, expert.i, expert.strayed = Sim(), 1, True
    expert.targets = [np.array([2.0 * k, 0.0, 0.0]) for k in range(4)]
    expert.sim.p = np.array([4.6, 0.0, 0.8])
    expert._aim()
    assert expert.i == 3                                        # went by target 2 as well: 0.6 m past, 0.8 m off
    expert.i, expert.sim.p = 1, np.array([2.6, 0.0, 0.8])
    expert._aim()
    assert expert.i == 2
    expert.i, expert.sim.p = 1, np.array([1.0, 0.0, 0.8])
    expert._aim()
    assert expert.i == 1


def test_what_if_tries_the_disagreeing_answers_and_changes_nothing(tmp_path):
    """--what_if: where the student's answer differs from the expert's, both are tried in the simulator and undone.
    The rollout runs and ends as without it."""
    import functools

    c = _collector()
    labels, answers = ["left 45", "forward 75", "forward 50", "stop"], ["left 45", "forward 25", "stop", "stop"]
    obs = {"rgb": np.zeros((4, 4, 3), np.uint8)}
    plain_env, expert, agent = _world(labels, answers)
    plain = c.rollout(plain_env, obs, expert, agent, "q", c.schedule(0.0, None, 1), random.Random(0), str(tmp_path), 100)
    env, expert, agent = _world(labels, answers)
    probe = functools.partial(c.what_if, turn=lambda sim, state, goal: 0.0)
    rows, frames, end, stops = c.rollout(env, obs, expert, agent, "q", c.schedule(0.0, None, 1), random.Random(0),
                                         str(tmp_path), 100, what_if=probe)
    assert [{k: v for k, v in d.items() if k != "what_if"} for d in rows] == plain[0] and (frames, end) == plain[1:3]
    assert np.allclose(env.sim.p, plain_env.sim.p)
    assert ["what_if" in d for d in rows] == [False, True, True, False]
    tried = rows[1]["what_if"]                                  # at 0.0 m: student forward 25, expert forward 75
    assert tried["student"]["dist"] == 4.75 and tried["expert"]["dist"] == 4.25
    assert tried["student"]["moved"] == 0.25 and tried["expert"]["moved"] == 0.75
    assert tried["student"]["dist_target"] == 4.75                # the expert's target here is the goal
    stop = rows[2]["what_if"]                                   # at 0.25 m: a stop stays where it is
    assert stop["student"]["dist"] == 4.75 and stop["student"]["moved"] == 0.0 and stop["expert"]["dist"] == 4.25


def test_parallel_workers_split_the_round_and_merge_into_one_record_file(tmp_path):
    c = _collector()
    episodes = [str(i) for i in range(10)]
    shares = [c.shard_of(episodes, {"4"}, (k, 3)) for k in range(3)]
    assert sorted(e for share in shares for e in share) == [e for e in episodes if e != "4"]
    assert not set(shares[0]) & set(shares[1]) and not set(shares[1]) & set(shares[2])
    assert c.shard_of(episodes, set(), (0, 1)) == episodes

    out = str(tmp_path)
    assert c.records_file(out, (0, 1)) == os.path.join(out, "episodes.jsonl")
    rec = lambda e: {"episode_id": e, "rows": [_decision(0, 1, STOP, STOP, "expert")], "frames": 1}
    with open(c.records_file(out, (0, 1)), "w") as f:
        f.write(json.dumps(rec("0")) + "\n")
    for k, share in enumerate([["1", "2"], ["3"]]):
        with open(c.records_file(out, (k, 2)), "w") as f:
            f.writelines(json.dumps(rec(e)) + "\n" for e in share)
    with open(c.records_file(out, (1, 2)), "a") as f:        # a rollout already merged before is not doubled
        f.write(json.dumps(rec("0")) + "\n")
    assert sorted(r["episode_id"] for r in c.read_records(out)) == ["0", "0", "1", "2", "3"]

    c.merge_shards(out)
    assert sorted(os.listdir(out)) == ["episodes.jsonl"]
    assert sorted(r["episode_id"] for r in c.read_records(out)) == ["0", "1", "2", "3"]
    c.merge_shards(out)
    assert len(c.read_records(out)) == 4
