#!/usr/bin/env bash
# F_full2_dd: F_full2 (final_runs.sh stage 2) without the balance copies (--dedupe), next to it on the GPU. One change
# to compare: NaVILA's annotations and the DAgger rounds repeat stop rows (x3, RxR x5) and 30 / 45 degree turns (x2),
# and F_full says stop 1.66 times as often as the labels do (runs/f1, 12-11). Everything else is F_full2's: the same
# start (F_full), steps and data. Not the teacher: F_full2 also distilled runs/teacher_dagger2 (87,554 of round 2's
# 222,130 rows, its log), this run did not, so the two differ in that too (2026-12-16; NaVILA's P(stop) on those rows
# matches R2R's, so the copies, not the teacher, explain the stopping difference).
#   cd ~/light_nav && git pull
#   nohup bash scripts/server/dedupe_run.sh > logs/dedupe_run.log 2>&1 &
# A script of its own, so that pulling it leaves final_runs.sh alone while F_full2 runs. Rerun after a stop: resumes.
source "$(dirname "$0")/common.sh"
source "$(dirname "$0")/runs_lib.sh"
ARGS=()
export FEATURES="${FEATURES:-$DATA/features/siglip2_g2}" RXR=1
QUOTA="$(cpu_quota)"
export WORKERS="$(clamp $(( QUOTA / 4 )) 2 8)" THREADS="$(clamp $(( QUOTA / 4 )) 2 4)"

need() { [ -e "$1" ] || { log "missing $1: $2"; exit 1; }; }
need "$ROOT/F_full.tar.gz" "final_runs.sh 1 first"
need "$FEATURES/dagger2.done" "final_runs.sh 2 extracts DAgger round 2"
need "$ROOT/data/dagger/round2/episodes.jsonl" "dagger2.tar from the lab PC"
need "$RUNS/teacher/teacher_probs.npy" "scripts/server/teacher_merge.sh"

gpu_report
cd "$ROOT"
INIT="$RUNS/F_full/last" STEPS=12000 logged F_full2_dd --grids 2 2 --pose --teacher_agree_only --teacher "$RUNS/teacher" \
    --extra dagger1 "$ROOT/data/dagger/round1/annotations.json" \
    --extra dagger2 "$ROOT/data/dagger/round2/annotations.json" \
    --eval_every 3000 --keep_every 12000 --dedupe
