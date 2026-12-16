"""B probe: do the frozen SigLIP2 2x2 features of two consecutive decision frames tell which answer ran between them?

Samples: DAgger rounds 1 and 2, decision j -> j+1, label = rows[j]["run"] (the executed answer, not the expert's),
frames rows[j]["frames"]-1 and rows[j+1]["frames"]-1, as rendered (not mirrored). Split by scene.
Inputs compared: current frame only (a prior from the view), and the pair [a, b, b - a]. Measurement only
(docs/plan_v2/3_progress_stop.md, 라). Needs data/features/siglip2_g2/dagger{1,2} and data/dagger/round{1,2}.

    python scripts/probe_motion.py
"""
import os
import json
import random
import sys
from collections import Counter, defaultdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lightnav.questions import STOP  # noqa: E402

FEAT = os.path.join(ROOT, "data", "features", "siglip2_g2")
NAMES = ["stop", "F25", "F50", "F75", "L15", "L30", "L45", "R15", "R30", "R45"]
rng = random.Random(0)

eps = []
for r in (1, 2):
    for line in open(os.path.join(ROOT, "data", "dagger", "round%d" % r, "episodes.jsonl")):
        e = json.loads(line)
        eps.append(("dagger%d" % r, e))
scenes = sorted({e["scene"] for _, e in eps})
rng.shuffle(scenes)
val_scenes = set(scenes[: len(scenes) // 5])
rng.shuffle(eps)

def collect(pool, n_eps):
    X, Y, gaps = [], [], Counter()
    for src, e in pool[:n_eps]:
        rows = e["rows"]
        arr = np.load("%s/%s/%s.npy" % (FEAT, src, e["episode_id"]), mmap_mode="r")
        for j in range(len(rows) - 1):
            run = rows[j]["run"]
            if run == STOP:
                continue
            a, b = rows[j]["frames"] - 1, rows[j + 1]["frames"] - 1
            if b >= arr.shape[1]:
                continue
            gaps[(NAMES[run], b - a)] += 1
            X.append(np.stack([arr[0, a, :4], arr[0, b, :4]]).astype(np.float32))   # [2, 4, 768]
            Y.append(run)
    return torch.tensor(np.stack(X)), torch.tensor(Y), gaps

train_pool = [x for x in eps if x[1]["scene"] not in val_scenes]
val_pool = [x for x in eps if x[1]["scene"] in val_scenes]
Xtr, Ytr, gaps = collect(train_pool, 2500)
Xva, Yva, _ = collect(val_pool, 600)
print("scenes: %d train, %d val | samples: %d train, %d val" % (len(scenes) - len(val_scenes), len(val_scenes), len(Ytr), len(Yva)))
print("frame gap per answer (sanity: F25/L15 = 1, F50/L30 = 2, F75/L45 = 3):",
      sorted(gaps.items())[:12])
print("val label counts:", {NAMES[k]: v for k, v in sorted(Counter(Yva.tolist()).items())})

dev = "cuda" if torch.cuda.is_available() else "cpu"

def features(X, kind):
    a, b = X[:, 0].flatten(1), X[:, 1].flatten(1)
    return {"current only": b, "pair [a, b, b-a]": torch.cat([a, b, b - a], 1)}[kind]

def fit(kind, hidden, Xtr, Ytr, Xva, Yva, classes):
    keep_tr = torch.isin(Ytr, torch.tensor(classes)); keep_va = torch.isin(Yva, torch.tensor(classes))
    remap = {c: i for i, c in enumerate(classes)}
    ytr = torch.tensor([remap[int(y)] for y in Ytr[keep_tr]]); yva = torch.tensor([remap[int(y)] for y in Yva[keep_va]])
    xtr, xva = features(Xtr[keep_tr], kind), features(Xva[keep_va], kind)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-4
    xtr, xva = ((xtr - mu) / sd).to(dev), ((xva - mu) / sd).to(dev)
    ytr, yva = ytr.to(dev), yva.to(dev)
    k = len(classes)
    net = (torch.nn.Linear(xtr.shape[1], k) if not hidden else
           torch.nn.Sequential(torch.nn.Linear(xtr.shape[1], hidden), torch.nn.GELU(), torch.nn.Dropout(0.3),
                               torch.nn.Linear(hidden, k))).to(dev)
    w = torch.bincount(ytr, minlength=k).float(); w = (w.sum() / (k * w.clamp(min=1))).to(dev)   # balanced classes
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    best = (0, None)
    for epoch in range(40):
        net.train()
        perm = torch.randperm(len(ytr), device=dev)
        for i in range(0, len(perm), 512):
            idx = perm[i:i + 512]
            loss = torch.nn.functional.cross_entropy(net(xtr[idx]), ytr[idx], weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pred = net(xva).argmax(1)
        recall = [((pred == c) & (yva == c)).sum().item() / max(1, (yva == c).sum().item()) for c in range(k)]
        bal = sum(recall) / k
        if bal > best[0]:
            best = (bal, recall, torch.bincount(yva * k + pred, minlength=k * k).view(k, k).cpu().tolist())
    return best

for title, classes in (("forward distance (F25/F50/F75)", [1, 2, 3]),
                       ("turn size, left and right (L15/L30/L45/R15/R30/R45)", [4, 5, 6, 7, 8, 9]),
                       ("all 9 moves", list(range(1, 10)))):
    print("\n== %s, chance (balanced) %.3f" % (title, 1 / len(classes)))
    for kind in ("current only", "pair [a, b, b-a]"):
        for hidden in (0, 512):
            bal, recall, conf = fit(kind, hidden, Xtr, Ytr, Xva, Yva, classes)
            print("  %-18s %-7s balanced acc %.3f | recall %s" % (
                kind, "linear" if not hidden else "MLP", bal,
                " ".join("%s %.2f" % (NAMES[c], r) for c, r in zip(classes, recall))))
            if kind.startswith("pair") and hidden and len(classes) <= 6:
                print("    confusion (rows true, cols predicted):", conf)
