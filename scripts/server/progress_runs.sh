#!/usr/bin/env bash
# The progress question (docs/plan_v2/3_progress_stop.md) as one change: two 3,000-step fine-tunes of one model side by
# side on the same data, with the question (<name>_prog) and without it (<name>_noprog). Pick between them by a paired
# val_seen 400 drive on the lab PC. Arguments after the name go to both runs' scripts/train.py (--dedupe when the
# model was trained with it).
#   cd ~/light_nav && git pull
#   nohup bash scripts/server/progress_runs.sh F_full2 > logs/progress_runs.log 2>&1 &
#   nohup bash scripts/server/progress_runs.sh F_full2_dd --dedupe > logs/progress_runs.log 2>&1 &
# Needs runs/<name>/last and data/progress/{r2r,dagger1,dagger2}.json from the lab PC (scripts/progress_labels.py,
# about 10 MB; upload them). The data are F_full2's: R2R + RxR + DAgger rounds 1 and 2, NaVILA's distribution where
# it agrees. RxR has no distances, so only R2R and the DAgger rows get the question. With it the navigation share of
# the samples is 65% instead of 80% (matching 20%, progress 15%). Rerun after a stop: finished runs are skipped.
source "$(dirname "$0")/common.sh"
source "$(dirname "$0")/runs_lib.sh"
NAME="${1:?usage: progress_runs.sh <model in runs/> [train.py arguments]}"
shift
ARGS=("$@")
export FEATURES="${FEATURES:-$DATA/features/siglip2_g2}" RXR=1
QUOTA="$(cpu_quota)"
export WORKERS="$(clamp $(( QUOTA / 4 )) 2 8)" THREADS="$(clamp $(( QUOTA / 4 )) 2 4)"

need() { [ -e "$1" ] || { log "missing $1: $2"; exit 1; }; }
need "$RUNS/$NAME/last/model.safetensors" "train $NAME first, or extract $NAME.tar.gz into runs/"
for s in r2r dagger1 dagger2; do
    need "$ROOT/data/progress/$s.json" "upload data/progress/$s.json from the lab PC"
done
need "$RUNS/teacher/teacher_probs.npy" "scripts/server/teacher_merge.sh"

DATA_RUN=(--grids 2 2 --pose --teacher_agree_only --teacher "$RUNS/teacher"
          --extra dagger1 "$ROOT/data/dagger/round1/annotations.json"
          --extra dagger2 "$ROOT/data/dagger/round2/annotations.json")
gpu_report
cd "$ROOT"
log "progress question on $NAME: ${NAME}_prog and ${NAME}_noprog, 3,000 steps each${ARGS[*]:+, plus ${ARGS[*]}}"
INIT="$RUNS/$NAME/last" STEPS=3000 logged "${NAME}_prog" "${DATA_RUN[@]}" --progress "$ROOT/data/progress" & p1=$!
INIT="$RUNS/$NAME/last" STEPS=3000 logged "${NAME}_noprog" "${DATA_RUN[@]}" & p2=$!
bad=""
wait "$p1" || bad="$bad ${NAME}_prog"
wait "$p2" || bad="$bad ${NAME}_noprog"
[ -z "$bad" ] || { log "not finished:$bad. Fix it, then rerun the same command."; exit 1; }
log "done; on the lab PC: tar -xzf <name>.tar.gz -C runs && SEEN=400 BASE=${NAME}_noprog bash scripts/local_drive.sh ${NAME}_prog"
