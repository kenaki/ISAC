#!/usr/bin/env bash
# The LatCom replication, step by step. Run from the repo root:
#   bash latcom/run_paper.sh <step> [<step> ...]
# Steps, in order. Every step resumes where it stopped, so rerunning a step is always safe.
#   candidates   both corpora -> <data_dir>/candidates/{train,dev}.jsonl                      CPU
#   filter       the receiver answers each question alone, then with the evidence           GPU
#   rationales   the writer model writes the target of every kept row                       GPU
#   traj         the sender's 40 latent steps for the Stage 1 rows and the held-out rows     GPU
#   stage1       Stage 1 training (continues from the newest checkpoint if there is one)     GPU
#   check        held-out check of the newest Stage 1 checkpoint (ours, not in the paper)    GPU
#   data         = candidates filter rationales traj
#   all          = data stage1 check
#   smoke        the same chain on Qwen3-0.6B-Base with latcom/configs/smoke.yaml, then the unit tests
# Environment:
#   CONFIG     config file (default latcom/configs/paper.yaml)
#   PY         python command (default "python"); on the Spark: PY="docker exec -w /work/ISAC interlat python"
#   STOP_POD   1 = stop this RunPod pod when the script ends, also after an error (the volume keeps the data)
#   TRAIN_SET  extra key=value overrides for stage1, e.g. TRAIN_SET="receiver_device=cuda:1" on a 2-GPU pod
#   GPUS       number of GPUs for filter, rationales and traj (default 1): each step starts one copy per GPU
#              on its share of the rows, then joins the pieces. Training does not use this
# Logs: latcom/logs/<config name>/<step>.log (appended).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
CONFIG="${CONFIG:-latcom/configs/paper.yaml}"
GPUS="${GPUS:-1}"
if [ -z "${HF_HOME:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ] && [ -d /workspace ]; then export HF_HOME=/workspace/hf; fi
export TOKENIZERS_PARALLELISM=false

stop_pod() {
  if [ "${STOP_POD:-0}" = "1" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
    echo "stopping pod $RUNPOD_POD_ID"
    runpodctl pod stop "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID" || true
  fi
}
trap stop_pod EXIT

run() {  # run <log name> <module> [args...]: one python module with the config, output to screen and log
  local name="$1"; shift
  local log="latcom/logs/$(basename "$CONFIG" .yaml)/$name.log"
  mkdir -p "$(dirname "$log")"
  echo "=== $(date -u +%F' '%T) $* (config $CONFIG)" | tee -a "$log"
  $PY -m "$@" 2>&1 | tee -a "$log"
}

fan() {  # fan <log name> <module> [args...]: like run, but with GPUS > 1 one copy per GPU does its share first
  local name="$1"; shift
  if [ "$GPUS" -gt 1 ]; then
    local pids=() i log p
    for ((i = 0; i < GPUS; i++)); do
      log="latcom/logs/$(basename "$CONFIG" .yaml)/$name.gpu$i.log"
      mkdir -p "$(dirname "$log")"
      echo "=== $(date -u +%F' '%T) $* --shard $i/$GPUS on GPU $i -> $log"
      CUDA_VISIBLE_DEVICES=$i $PY -m "$@" --shard "$i/$GPUS" >> "$log" 2>&1 &
      pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p"; done  # a failed copy stops the script here
  fi
  run "$name" "$@"  # with GPUS > 1 this joins the pieces; with 1 it does all the work
}

step() {
  case "$1" in
    candidates)
      run candidates latcom.data_qa --config "$CONFIG" --split train
      run candidates latcom.data_qa --config "$CONFIG" --split dev ;;
    filter)
      fan filter latcom.filter_qa --config "$CONFIG" --split dev
      fan filter latcom.filter_qa --config "$CONFIG" --split train ;;
    rationales)
      fan rationales latcom.rationales --config "$CONFIG" --split dev
      fan rationales latcom.rationales --config "$CONFIG" --split train ;;
    traj)
      fan traj latcom.cache_traj --config "$CONFIG" --split dev
      fan traj latcom.cache_traj --config "$CONFIG" --split train_s1 ;;
    stage1)
      run stage1 latcom.train --config "$CONFIG" --resume auto ${TRAIN_SET:+--set $TRAIN_SET} ;;
    check)
      local run_dir
      run_dir="$($PY -c "import sys, yaml; c = yaml.safe_load(open(sys.argv[1])); print(c['runs_dir'] + '/' + c['train']['run_name'])" "$CONFIG" | tail -1)"
      run check latcom.eval_pivot --config "$CONFIG" --arms qa --ckpt "$run_dir" ;;
    data)
      for s in candidates filter rationales traj; do step "$s"; done ;;
    all)
      for s in data stage1 check; do step "$s"; done ;;
    smoke)
      local CONFIG=latcom/configs/smoke.yaml
      for s in data stage1 check; do step "$s"; done
      run tests pytest latcom/tests -q -p no:cacheprovider ;;
    *)
      echo "unknown step: $1 (see the top of latcom/run_paper.sh)"; exit 2 ;;
  esac
}

[ $# -ge 1 ] || { sed -n 2,20p "$0"; exit 2; }
for s in "$@"; do step "$s"; done
echo "=== $(date -u +%F' '%T) done: $*"
