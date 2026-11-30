#!/usr/bin/env bash
# The whole paid run, in order: the latent actor and the two text actors. It then names each one's best
# checkpoint. Scoring is done on the Spark afterwards (SCORE=1 scores here instead). Run it detached;
# finished stages are skipped on a rerun.
#
#   setsid nohup bash scripts/bird/pod_all.sh > /workspace/pod_all.log 2>&1 &
#
# STOP_POD=1 stops the RunPod pod at the end (also when a stage fails), so it stops billing.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
S=$ROOT/scripts/bird
finish() { [ -n "${STOP_POD:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ] && runpodctl stop pod "$RUNPOD_POD_ID"; exit "$1"; }
train() {  # arm seed
  local run=bird-4b-$1-s$2
  if grep -q "train $run finished" "$ROOT/interlat/logs/bird/pod_all_stages.log" 2>/dev/null; then echo "skip $run (finished)"; return 0; fi
  bash "$S/pod_train.sh" "$1" "$2" | tee -a "$ROOT/interlat/logs/bird/pod_all_stages.log"
  grep -q "train $run finished" "$ROOT/interlat/logs/bird/pod_all_stages.log"
}
mkdir -p "$ROOT/interlat/logs/bird"
train latent 1 || finish 1
train text 1   || finish 1
train text 2   || finish 1
cd "$ROOT/interlat"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f /workspace/venv/bin/activate ]; then source /workspace/venv/bin/activate; fi
for run in bird-4b-latent-s1 bird-4b-text-s1 bird-4b-text-s2; do
  echo "best checkpoint of $run: $(python "$S/best_step.py" "$run" -v 2>&1 | tr '\n' ' ')"
done
# Scoring runs on the Spark by default (free; download the best checkpoints, see POD.md). SCORE=1 does it here.
if [ -n "${SCORE:-}" ]; then
  bash "$S/pod_score.sh" bird-4b-latent-s1 best latent,wrong,text,none || finish 1
  bash "$S/pod_score.sh" bird-4b-text-s1 best text,none || finish 1
  bash "$S/pod_score.sh" bird-4b-text-s2 best text,none || finish 1
fi
echo "[$(date -u +%FT%TZ)] ALL DONE"
finish 0
