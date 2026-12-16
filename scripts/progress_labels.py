"""Geodesic metres to the goal at every frame of the training episodes, for the progress question
(docs/plan_v2/3_progress_stop.md; Python 3.8, env_vlnce). Habitat replays the low-level actions that ran: NaVILA's
for R2R, the decisions' "run" for a DAgger round. Rollouts from round 3 on record "dist" themselves; this fills R2R
and rounds 1 and 2.

    env_vlnce/bin/python scripts/progress_labels.py --source r2r
    env_vlnce/bin/python scripts/progress_labels.py --source dagger2 --rollouts data/dagger/round2/episodes.jsonl

Output: data/progress/<source>.json, {episode: {"start": metres, "dist": [metres at frame 0, 1, ...],
"path": [...], "along": [...]}}, up to the last decision's frame. "path" is the straight-line metres to the nearest
point of the reference path (R2R's train_gt locations; more than 3 m is off the route, as in failure_types.py) and
"along" that point's share of the path length. A rerun continues and fills episodes stored without "path". Checks: an
R2R episode must end within 3 m of the goal, and a DAgger rollout that ended by stop must end at its recorded
final_distance.
"""
import argparse
import gzip
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eval_vlnce as E                                                          # noqa: E402
from collect_vlnce import navila_low_level                                      # noqa: E402
from lightnav.data import rollout_actions                                       # noqa: E402

SENSOR_PX = 32           # the frames are not used: a small render keeps each step cheap


def episodes(args):
    """episode id -> (low-level actions to replay, recorded final distance or None)."""
    if args.rollouts is None:
        return {ep: ([a for a in seq if a != 0], None) for ep, (seq, _) in navila_low_level(args.ann).items()}
    out = {}
    with open(args.rollouts) as f:
        for line in f:
            r = json.loads(line)
            out[r["episode_id"]] = (rollout_actions(r["rows"], r["episode_id"]),
                                    r["final_distance"] if r["end"] == "stop" else None)
    return out


class Route:
    """The reference path of an episode: `near(pos)` is (metres to its nearest point, that point's share of the path)."""

    def __init__(self, locations):
        self.points = np.asarray(locations, dtype=np.float64)
        steps = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(steps)])
        self.share = cum / (cum[-1] or 1.0)

    def near(self, pos):
        d = np.linalg.norm(self.points - np.asarray(pos, dtype=np.float64), axis=1)
        i = int(np.argmin(d))
        return round(float(d[i]), 2), round(float(self.share[i]), 3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="r2r, dagger1, dagger2, ...")
    p.add_argument("--rollouts", default=None, help="a DAgger round's episodes.jsonl; R2R when not given")
    p.add_argument("--ann", default=os.path.join(ROOT, "data", "NaVILA-Dataset", "R2R", "annotations.json"))
    p.add_argument("--gt", default=os.path.join(ROOT, "data", "vlnce", "r2r", "train_gt.json.gz"))
    p.add_argument("--out", default=os.path.join(ROOT, "data", "progress"))
    p.add_argument("--scenes_dir", default=os.path.join(ROOT, "data", "scene_datasets"))
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="episodes in this run (for checks)")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "%s.json" % args.source)
    done = json.load(open(path)) if os.path.exists(path) else {}
    want = episodes(args)
    train = set(E.episode_ids(E.SPLITS["r2r"], "train"))
    todo = [e for e in want if e in train and "path" not in done.get(e, {})]
    todo = todo[:args.limit] if args.limit else todo
    print("%s: %d episodes, %d done, %d to go" % (args.source, len(want), len(done), len(todo)), flush=True)
    if not todo:
        return

    with gzip.open(args.gt) as f:
        wanted = set(todo)
        routes = {str(k): Route(v["locations"]) for k, v in json.load(f).items() if str(k) in wanted}
    os.chdir(E.NAVILA_EVAL)
    sys.path.insert(0, E.NAVILA_EVAL)
    import habitat
    import habitat_extensions  # noqa: F401

    config = E.make_config(SimpleNamespace(scenes_dir=args.scenes_dir, gpu=args.gpu, turn_angle=None),
                           E.SPLITS["r2r"], todo, "train")
    config.defrost()
    config.TASK_CONFIG.SIMULATOR.RGB_SENSOR.WIDTH = config.TASK_CONFIG.SIMULATOR.RGB_SENSOR.HEIGHT = SENSOR_PX
    config.freeze()
    env = habitat.Env(config=config.TASK_CONFIG)
    started, bad = time.time(), []
    for k in range(len(env.episodes)):
        env.reset()
        ep = env.current_episode
        eid, goal = str(ep.episode_id), ep.goals[0].position
        actions, final = want[eid]

        d, off, along = [], [], []

        def record():
            pos = env.sim.get_agent_state().position
            d.append(round(float(env.sim.geodesic_distance(pos, goal)), 3))
            m, share = routes[eid].near(pos)
            off.append(m)
            along.append(share)

        record()
        for a in actions:
            env.step(a)
            record()
        done[eid] = {"start": d[0], "dist": d, "path": off, "along": along}
        if (final is None and args.rollouts is None and d[-1] >= 3.0) or (final is not None and abs(d[-1] - final) > 0.01):
            bad.append((eid, d[-1], final))
        if (k + 1) % 500 == 0 or k + 1 == len(env.episodes):
            with open(path, "w") as f:
                json.dump(done, f)
            print("%d / %d episodes, %.2f s each, replay check failed in %d" % (
                k + 1, len(env.episodes), (time.time() - started) / (k + 1), len(bad)), flush=True)
    env.close()
    if bad:
        print("replay check failed (episode, last distance, recorded final distance):", bad[:10], flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
