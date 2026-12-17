#!/usr/bin/env bash
# One DAgger round on the lab PC or the server (design_C_review.md, step 2): the student of <checkpoint> drives R2R
# training episodes in Habitat, NaVILA's expert labels every decision, and the frames are stored as features of the
# frozen SigLIP2.
#   nohup bash scripts/dagger_round.sh 1 runs/D/last > logs/dagger_round1.log 2>&1 &
# Round n runs the expert's answer with probability 0.75^n (VLN-CE's schedule), or with ALPHA=0.5 with the adaptive
# probability 1 - 0.5^(t / T) after t of the T steps of NaVILA's episode (collect_dagger.py --alpha; the student drives
# the start of every rollout). A round keeps the rule it was started with. Stop and rerun at any time: finished
# rollouts are kept. About 5 s per rollout: 7 hours for the default 5,000, and about 1 MB of features each.
# The frames stay in data/dagger/round<n>/frames (about 10 GB a round), so another encoder can store its features
# later without driving again; DELETE_FRAMES=1 removes each rollout's frames once its features are stored (round 1 did).
# WHAT_IF=1 also tries the student's disagreeing answers and the expert's in the simulator and keeps both outcomes
# (collect_dagger.py --what_if, docs/plan_v2/1_dagger.md 7); round 3 on.
# WORKERS=n drives with n students and n collectors at once, each on every n-th episode (about 2.2x faster with 3 on
# the lab PC, whose 16 GB fit 3 students). THREADS (default: CPU cores / 2n, the cgroup quota on the server, where
# nproc shows 128 cores and 16 may be used) limits each process's torch / OpenMP threads; without it the processes
# crowd each other off the CPU and the round crawls.
#   ALPHA=0.5 WHAT_IF=1 WORKERS=5 nohup bash scripts/dagger_round.sh 3 runs/<student>/last > logs/dagger_round3.log 2>&1 &
# Output: data/dagger/round<n>/annotations.json and data/features/siglip2_g2/dagger<n>/, for
#   scripts/train.py --features data/features/siglip2_g2 --extra dagger<n> data/dagger/round<n>/annotations.json
# The features are SigLIP2 B/16 224 px at a 2 x 2 grid (run D's); for the 256 px students of design_C_review.md 5.5:
#   VISION=google/siglip2-base-patch16-256 GRID=4 FEATURES=data/features/siglip2_256_g4 bash scripts/dagger_round.sh ...
set -u
ROUND="${1:?round number (1, 2, ...)}"
CKPT="${2:?checkpoint folder of the student that drives}"
EPISODES="${EPISODES:-5000}"
CHUNK="${CHUNK:-500}"
PORT="${PORT:-8766}"
WORKERS="${WORKERS:-1}"
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/assets/hf_cache"
OUT="data/dagger/round$ROUND"
FEATURES="${FEATURES:-data/features/siglip2_g2}"
VISION="${VISION:-google/siglip2-base-patch16-224}"
GRID="${GRID:-2}"
if [ -n "${ALPHA:-}" ]; then
    RULE=(--alpha "$ALPHA"); DRIVER="adaptive beta, alpha $ALPHA"
else
    BETA="$(env/bin/python -c "print(round(0.75 ** $ROUND, 4))")"
    RULE=(--beta "$BETA"); DRIVER="beta $BETA"
fi
mkdir -p logs "$OUT"

cores() {  # CPU cores this machine or container may use: the cgroup quota when there is one
    local q p
    if read -r q p 2>/dev/null < /sys/fs/cgroup/cpu.max && [ "$q" != max ]; then echo $(( (q + p - 1) / p )); else nproc; fi
}
CORES="$(cores)"
THREADS="${THREADS:-$(( CORES / (2 * WORKERS) > 0 ? CORES / (2 * WORKERS) : 1 ))}"
threads() { echo env OMP_NUM_THREADS="$1" MKL_NUM_THREADS="$1" OPENBLAS_NUM_THREADS="$1" NUMEXPR_NUM_THREADS="$1" \
    TOKENIZERS_PARALLELISM=false; }
read -ra LIMIT <<< "$(threads "$THREADS")"     # env execs the program, so $! below is the student itself
read -ra LIMIT_ALL <<< "$(threads "$CORES")"

SERVERS=()
trap 'kill "${SERVERS[@]}" 2>/dev/null' EXIT
for k in $(seq 0 $((WORKERS - 1))); do
    "${LIMIT[@]}" env/bin/python -m lightnav.server --ckpt "$CKPT" --port $((PORT + k)) \
        > "logs/dagger_round${ROUND}_student$k.log" 2>&1 &
    SERVERS+=($!)
done
for k in $(seq 0 $((WORKERS - 1))); do
    for _ in $(seq 1 100); do
        curl -s -m 2 "http://127.0.0.1:$((PORT + k))/health" > /dev/null && break
        kill -0 "${SERVERS[$k]}" 2>/dev/null || { echo "student $k did not start: logs/dagger_round${ROUND}_student$k.log"; exit 1; }
        sleep 3
    done
done
echo "round $ROUND: student $CKPT, $DRIVER, $EPISODES rollouts, $WORKERS workers, $THREADS threads each ($CORES cores)"

collect() {  # worker k: its next chunk of rollouts; returns collect_dagger.py's code (3: nothing left)
    local k="$1" tag=""
    [ "$WORKERS" -gt 1 ] && tag="[worker $k] "
    "${LIMIT[@]}" env_vlnce/bin/python scripts/collect_dagger.py --out "$OUT" --url "http://127.0.0.1:$((PORT + k))" \
        "${RULE[@]}" --episodes "$EPISODES" --seed "$ROUND" --limit $(( (CHUNK + WORKERS - 1) / WORKERS )) \
        --shard "$k/$WORKERS" ${WHAT_IF:+--what_if} 2>&1 \
        | grep --line-buffered -E "rollouts|so far|Error|Traceback" | sed -u "s/^/$tag/"
    return "${PIPESTATUS[0]}"
}

while true; do
    PIDS=() CODES=()
    for k in $(seq 0 $((WORKERS - 1))); do collect "$k" & PIDS+=($!); done
    for pid in "${PIDS[@]}"; do wait "$pid"; CODES+=($?); done
    if [ "$WORKERS" -gt 1 ]; then
        env_vlnce/bin/python scripts/collect_dagger.py --out "$OUT" --merge 2>&1 | grep --line-buffered -E "so far|Error|Traceback"
    fi
    "${LIMIT_ALL[@]}" env/bin/python scripts/cache_features.py --source "dagger$ROUND" --ann "$OUT/annotations.json" \
        --frames "$OUT/frames" --out "$FEATURES" --vision_encoder "$VISION" --grid "$GRID" \
        ${DELETE_FRAMES:+--delete_frames} 2>&1 | grep --line-buffered -E "episodes|Error|Traceback"
    finished=1
    for code in "${CODES[@]}"; do
        case "$code" in
            3) ;;
            0) finished=0 ;;
            *) echo "collection stopped with code $code"; exit 1 ;;
        esac
    done
    [ "$finished" = 1 ] && break
done
echo "done: $(ls "$FEATURES/dagger$ROUND" | wc -l) rollouts stored in $FEATURES/dagger$ROUND"
cat "$OUT/summary.json"
