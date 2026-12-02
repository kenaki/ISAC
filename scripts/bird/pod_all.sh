#!/usr/bin/env bash
# The whole paid run, in order: the latent actor, then the text actor (a second text seed, the same-channel
# control, was dropped on 2026-11-30 to save cost: `bash pod_train.sh text 2` adds it). It then names each one's best
# checkpoint. Scoring is done on the Spark afterwards (SCORE=1 scores here instead). Run it detached;
# finished stages are skipped on a rerun.
#
#   setsid nohup bash scripts/bird/pod_all.sh > /workspace/pod_all.log 2>&1 &
#
# STOP_POD=1 stops the RunPod pod at the end (also when a stage fails), so it stops billing.
# BENCH (bird) and NAME (<BENCH>-4b) pick the bench and the run prefix, as in pod_train.sh.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
S=$ROOT/scripts/bird
export BENCH=${BENCH:-bird}
export NAME=${NAME:-$BENCH-4b}
L=$ROOT/interlat/logs/$BENCH
# The pod's id is in the environment of a login shell. A command started another way (ssh host 'cmd') does not
# have it; RunPod keeps it in /etc/rp_environment. That file also resets PATH, so it is read in a subshell only.
# Without the id the script used to skip the stop without a word, and the pod kept billing.
RP_ENV=${RP_ENV:-/etc/rp_environment}
POD_ID=${RUNPOD_POD_ID:-}
if [ -z "$POD_ID" ] && [ -r "$RP_ENV" ]; then POD_ID=$( (set +u; . "$RP_ENV" >/dev/null 2>&1; echo "${RUNPOD_POD_ID:-}") ); fi
if [ -n "${STOP_POD:-}" ]; then
  if [ -z "$POD_ID" ]; then echo "WARNING: STOP_POD is set but the pod's id is unknown (no RUNPOD_POD_ID): THIS POD WILL NOT STOP BY ITSELF"
  elif ! ( set +u; [ -r "$RP_ENV" ] && . "$RP_ENV" >/dev/null 2>&1; command -v runpodctl >/dev/null 2>&1 ); then
    echo "WARNING: STOP_POD is set but runpodctl is not on PATH: THIS POD WILL NOT STOP BY ITSELF"
  else echo "STOP_POD: pod $POD_ID is stopped when this script ends, also when a stage fails"; fi
fi
finish() {
  if [ -n "${STOP_POD:-}" ]; then
    if [ -z "$POD_ID" ]; then echo "STOP_POD is set but the pod's id is unknown: stop the pod in the RunPod console"
    else ( set +u; [ -r "$RP_ENV" ] && . "$RP_ENV" >/dev/null 2>&1; runpodctl stop pod "$POD_ID" ) \
           || echo "COULD NOT STOP THE POD: stop it in the RunPod console"; fi
  fi
  exit "$1"
}
train() {  # arm seed
  local run=$NAME-$1-s$2
  if grep -q "train $run finished" "$L/pod_all_stages.log" 2>/dev/null; then echo "skip $run (finished)"; return 0; fi
  bash "$S/pod_train.sh" "$1" "$2" | tee -a "$L/pod_all_stages.log"
  grep -q "train $run finished" "$L/pod_all_stages.log"
}
mkdir -p "$L"
train latent 1 || finish 1
train text 1   || finish 1
cd "$ROOT/interlat"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f /workspace/venv/bin/activate ]; then source /workspace/venv/bin/activate; fi
for run in $NAME-latent-s1 $NAME-text-s1; do
  echo "best checkpoint of $run: $(python "$S/best_step.py" "$run" -v 2>&1 | tr '\n' ' ')"
done
# Scoring runs on the Spark by default (free; download the best checkpoints, see POD.md). SCORE=1 does it here.
if [ -n "${SCORE:-}" ] && [ "$BENCH" = bird ]; then
  bash "$S/pod_score.sh" bird-4b-latent-s1 best latent,wrong,text,none || finish 1
  bash "$S/pod_score.sh" bird-4b-text-s1 best text,none || finish 1
fi
echo "[$(date -u +%FT%TZ)] ALL DONE"
finish 0
