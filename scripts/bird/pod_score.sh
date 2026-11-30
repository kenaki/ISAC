#!/usr/bin/env bash
# Score one checkpoint on BIRD dev with one process per GPU, then print the table. Works on a pod and on
# the Spark (there, inside the container: docker exec interlat bash -c "cd /work/ISAC && bash scripts/bird/pod_score.sh ...").
#
#   bash scripts/bird/pod_score.sh <run> <step|best> <arms>      e.g.  bird-4b-latent-s1 best latent,wrong,text,none
#
# "best" = the saved checkpoint with the lowest validation loss. Env: NOTES (0,1,2,3), LIMIT (0 = all),
# RUN_DIR (data/bird/collect/full), BATCH (16). Rerunning resumes.
set -euo pipefail
RUN=${1:?run name}; STEP=${2:?step or best}; ARMS=${3:?arms}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT/interlat"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f /workspace/venv/bin/activate ]; then source /workspace/venv/bin/activate; fi
[ -d /workspace/hf ] && export HF_HOME=${HF_HOME:-/workspace/hf}
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
if [ "$STEP" = best ]; then
  STEP=$(python "$ROOT/scripts/bird/best_step.py" "$RUN" -v)
  echo "best saved checkpoint by validation loss: $STEP"
fi
OUT=results_bird/$RUN-$STEP
mkdir -p logs/bird "$OUT"
echo "[$(date -u +%FT%TZ)] score $RUN checkpoint $STEP, arms $ARMS, $NGPU process(es)"
for g in $(seq 0 $((NGPU - 1))); do
  CUDA_VISIBLE_DEVICES=$g python "$ROOT/scripts/bird/eval_actor.py" --ckpt "runs/$RUN/checkpoint-$STEP" \
    --run_dir "${RUN_DIR:-data/bird/collect/full}" --out "$OUT" --arms "$ARMS" --notes "${NOTES:-0,1,2,3}" \
    --limit "${LIMIT:-0}" --batch "${BATCH:-16}" --part "$g/$NGPU" > "logs/bird/score_${RUN}_${STEP}_p$g.log" 2>&1 &
done
wait
python "$ROOT/scripts/bird/eval_actor.py" --out "$OUT" --summarize
echo "[$(date -u +%FT%TZ)] score $RUN done -> interlat/$OUT"
