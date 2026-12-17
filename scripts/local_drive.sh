#!/usr/bin/env bash
# Drive a checkpoint on the 100 val_seen and 100 val_unseen R2R episodes every model so far was driven on, and
# compare it with D on the same episodes (lab PC only: Habitat). About 20 minutes; finished episodes are skipped.
#   bash scripts/local_drive.sh L0_r2r                  # runs/L0_r2r/last -> runs/eval/L0_r2r/
# For a checkpoint trained on the server: tar -xzf <name>.tar.gz -C runs first.
# Pick between experiments on val_seen; val_unseen is for the final comparison only.
# SEEN=400 drives 400 val_seen episodes instead (runs/eval/<name>/r2r_valseen_400, a superset of the 100), the size
# models are picked on from 2026-11-20 (design_C_review.md 5.9); BASE (default D) is the run compared against.
#   SEEN=400 bash scripts/local_drive.sh L0_r2r && SEEN=400 BASE=L0_r2r bash scripts/local_drive.sh H1
# POSE=off sends no poses, so a student that reads them drives with every frame's pose unknown (5.11's check):
# results in runs/eval/<name>/<part>_nopose, compared with the same student with poses.
#   SEEN=400 POSE=off BASE=P1 bash scripts/local_drive.sh P1
# SET=dev drives the development set instead of the two subsets: every val_seen episode (r2r_valseen_all, 778) and
# the training episodes of the held-out scenes (r2r_held, 744, eval_vlnce.py --held), compared with BASE on both
# together (r2r_dev). Same-machine comparisons only: the same checkpoint on the lab PC and on the server flips the
# outcome of 1 in 6 episodes (2026-12-17). Never val_unseen.
#   SET=dev BASE=F_full bash scripts/local_drive.sh F_full_dd_pose
# SET=unseen drives every val_unseen episode (r2r_unseen_all, 1,839), the number to report; compare only with a BASE
# driven on the same machine.
#   SET=unseen BASE=F_full bash scripts/local_drive.sh F_d3_sig
# THREADS (default: CPU cores / 2, the cgroup quota on the server) limits each process's torch / OpenMP threads; with
# several drives at once give each THREADS = cores / (2 x drives), or they crowd each other off the CPU.
set -u
NAME="${1:?run name (runs/<name>/last)}"
PORT="${PORT:-8767}"
SEEN="${SEEN:-100}"
BASE="${BASE:-D}"
POSE="${POSE:-on}"
SET="${SET:-subsets}"
SUFFIX="" FLAGS=()
[ "$POSE" = off ] && SUFFIX=_nopose FLAGS=(--no_pose)
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/assets/hf_cache" TOKENIZERS_PARALLELISM=false
mkdir -p logs
[ -f "runs/$NAME/last/model.safetensors" ] || { echo "no checkpoint in runs/$NAME/last"; exit 1; }
cores() { local q p; if read -r q p 2>/dev/null < /sys/fs/cgroup/cpu.max && [ "$q" != max ]; then echo $(( (q + p - 1) / p )); else nproc; fi; }
T="${THREADS:-$(( $(cores) / 2 > 0 ? $(cores) / 2 : 1 ))}"
export OMP_NUM_THREADS="$T" MKL_NUM_THREADS="$T" OPENBLAS_NUM_THREADS="$T" NUMEXPR_NUM_THREADS="$T"

env/bin/python -m lightnav.server --ckpt "runs/$NAME/last" --port "$PORT" > "logs/${NAME}_student.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
for _ in $(seq 1 100); do
    curl -s -m 2 "http://127.0.0.1:$PORT/health" > /dev/null && break
    kill -0 $SERVER 2>/dev/null || { echo "the student did not start: logs/${NAME}_student.log"; exit 1; }
    sleep 3
done
if [ "$SET" = dev ]; then
    DRIVES=("val_seen r2r_valseen_all" "train r2r_held --held") SUBS=(r2r_dev)
elif [ "$SET" = unseen ]; then
    DRIVES=("val_unseen r2r_unseen_all") SUBS=(r2r_unseen_all)
else
    DRIVES=("val_seen r2r_valseen_$SEEN --episodes $SEEN" "val_unseen r2r_100 --episodes 100") SUBS=("r2r_valseen_$SEEN" r2r_100)
fi
for drive in "${DRIVES[@]}"; do
    read -r part sub more <<< "$drive"
    env_vlnce/bin/python scripts/eval_vlnce.py --split r2r --agent http --url "http://127.0.0.1:$PORT" \
        --part "$part" --out "runs/eval/$NAME/$sub$SUFFIX" ${more:-} "${FLAGS[@]}" 2>&1 \
        | grep --line-buffered -E "episodes|Error|Traceback"
done
if [ "$SET" = dev ]; then
    # both parts in one folder for the paired summary; the two sets number their episodes separately
    env/bin/python - "runs/eval/$NAME" "$SUFFIX" <<'EOF'
import json, os, sys
run, suffix = sys.argv[1], sys.argv[2]
out = os.path.join(run, "r2r_dev" + suffix)
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "episodes.jsonl"), "w") as f:
    for part, tag in (("r2r_valseen_all", "seen"), ("r2r_held", "held")):
        with open(os.path.join(run, part + suffix, "episodes.jsonl")) as g:
            for line in g:
                if line.strip():
                    r = json.loads(line)
                    r["episode_id"] = "%s:%s" % (tag, r["episode_id"])
                    f.write(json.dumps(r) + "\n")
EOF
fi
for sub in "${SUBS[@]}"; do
    echo "== $sub$SUFFIX ($BASE/$sub first)"
    if [ -f "runs/eval/$BASE/$sub/episodes.jsonl" ]; then
        env/bin/python scripts/eval_summary.py "runs/eval/$BASE/$sub" "runs/eval/$NAME/$sub$SUFFIX" --pair
    else
        echo "$BASE has not driven $sub: runs/eval/$NAME/$sub$SUFFIX alone"
        env/bin/python scripts/eval_summary.py "runs/eval/$NAME/$sub$SUFFIX"
    fi
done
