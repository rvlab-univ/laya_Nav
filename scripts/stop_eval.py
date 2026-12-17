"""When does a student first say stop? Every decision of the held-out R2R episodes (splits/val_scenes.json), along
the expert's path and in order, with the distance to the goal from scripts/progress_labels.py's replay. Training's
validation (5,000 random decisions) tracks accuracy, which rose while driving got worse (2026-12-17); this counts what
ends an episode instead:
    goal_stop     the first stop answer comes inside VLN-CE's 3 m success radius
    early_stop    it comes farther out (an episode ended short of the goal)
    no_stop       no stop answer on the whole path (the student would walk past the goal)
both for the argmax answers and as expectations over P(stop) (lower variance), plus how often the student says stop
for every labelled stop (pred_stop / true_stop; F_full 1.86, F_full_noprog 1.14, F_full_prog 0.83 on training's
validation). Open loop: the student never leaves the expert's path, so this screens checkpoints before a drive and
does not replace it.
    env/bin/python scripts/stop_eval.py --ckpt runs/F_full/last runs/F_full_noprog/last \\
        --features data/features/siglip2_g2 --out runs/stop_eval/prog.json
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lightnav import data as D                                   # noqa: E402
from lightnav import tasks as T                                  # noqa: E402
from lightnav.questions import GOAL_RADIUS, STOP                 # noqa: E402


def first_stops(episodes):
    """`episodes`: per episode, (P(stop), argmax is stop, metres to the goal) at each decision in order. Returns
    the shares of goal_stop / early_stop / no_stop by argmax and in expectation, and the distances of the argmax
    first stops."""
    hard = {"goal_stop": 0, "early_stop": 0, "no_stop": 0}
    soft = {"goal_stop": 0.0, "early_stop": 0.0, "no_stop": 0.0}
    where = []
    for steps in episodes:
        first = next((d for _, is_stop, d in steps if is_stop), None)
        if first is None:
            hard["no_stop"] += 1
        else:
            hard["goal_stop" if first < GOAL_RADIUS else "early_stop"] += 1
            where.append(first)
        alive = 1.0                                              # P(no stop answer so far)
        for p, _, d in steps:
            soft["goal_stop" if d < GOAL_RADIUS else "early_stop"] += alive * p
            alive *= 1.0 - p
        soft["no_stop"] += alive
    n = max(1, len(episodes))
    return ({k: round(v / n, 4) for k, v in hard.items()}, {k: round(v / n, 4) for k, v in soft.items()},
            [round(float(x), 2) for x in np.percentile(where, [25, 50, 75])] if where else None)


@torch.no_grad()
def probabilities(model, dataset, device, batch, workers, pad_id, to_device):
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=workers,
                        collate_fn=lambda b: D.collate(b, pad_id))
    out = []
    for b in loader:
        b = to_device(b, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(b)
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def main():
    data = os.path.join(ROOT, "data", "NaVILA-Dataset")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--r2r_ann", default=os.path.join(data, "R2R", "annotations.json"))
    p.add_argument("--r2r_frames", default=os.path.join(data, "R2R", "train"))
    p.add_argument("--features", default=None, help="stored frame features (the server's data/features/siglip2_g2)")
    p.add_argument("--only_available", action="store_true")
    p.add_argument("--split", default=os.path.join(ROOT, "splits", "val_scenes.json"))
    p.add_argument("--progress", default=os.path.join(ROOT, "data", "progress"))
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("lightnav_train", os.path.join(ROOT, "scripts", "train.py"))
    train = module_from_spec(spec)
    spec.loader.exec_module(train)
    targs = argparse.Namespace(r2r_ann=args.r2r_ann, r2r_frames=args.r2r_frames, rxr_ann=None, features=args.features,
                               only_available=args.only_available, split=args.split, out=None, r2r_scenes=None,
                               rxr_scenes=None, val_frac=None, seed=0, extra=[], dedupe=True)
    _, val_rows, roots = train.load_data(targs)
    dist = T.load_progress(args.progress, ["r2r"])
    rows = sorted((r for r in val_rows if r.source == "r2r" and "r2r:%s" % r.episode in dist),
                  key=lambda r: (int(r.episode) if r.episode.isdigit() else r.episode, r.step))
    by_episode = defaultdict(list)
    for i, r in enumerate(rows):
        by_episode[r.episode].append(i)
    true_stop = sum(r.label == STOP for r in rows)
    print("%d held-out R2R episodes, %d decisions, %d labelled stops" % (len(by_episode), len(rows), true_stop),
          flush=True)

    from lightnav.model import load
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {"episodes": len(by_episode), "decisions": len(rows), "true_stop": true_stop, "runs": []}
    for ckpt in args.ckpt:
        model, tok = load(ckpt)
        model.to(device).eval()
        poses = D.episode_poses(rows) if model.cfg.pose else None
        probs = probabilities(model, D.NavDataset(rows, roots, tok, model.cfg, poses=poses), device, args.batch,
                              args.workers, tok.pad_token_id, train.to_device)
        is_stop = probs.argmax(-1) == STOP
        episodes = [[(float(probs[i, STOP]), bool(is_stop[i]), dist["r2r:%s" % rows[i].episode][1][rows[i].n_frames - 1])
                     for i in idx] for idx in by_episode.values()]
        hard, soft, where = first_stops(episodes)
        run = {"ckpt": ckpt, "argmax": hard, "expected": soft, "first_stop_m_quartiles": where,
               "pred_stop_per_true_stop": round(float(is_stop.sum()) / max(1, true_stop), 3),
               "acc": round(float((probs.argmax(-1) == np.array([r.label for r in rows])).mean()), 4)}
        report["runs"].append(run)
        print(json.dumps(run), flush=True)
        del model
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print("| run | goal_stop | early_stop | no_stop | expected goal / early / none | first stop m (quartiles) | "
          "pred stop per true stop | acc |\n|---|---|---|---|---|---|---|---|")
    for r in report["runs"]:
        e = r["expected"]
        print("| %s | %.3f | %.3f | %.3f | %.3f / %.3f / %.3f | %s | %.2f | %.3f |" % (
            r["ckpt"], r["argmax"]["goal_stop"], r["argmax"]["early_stop"], r["argmax"]["no_stop"],
            e["goal_stop"], e["early_stop"], e["no_stop"], r["first_stop_m_quartiles"],
            r["pred_stop_per_true_stop"], r["acc"]))


if __name__ == "__main__":
    main()
