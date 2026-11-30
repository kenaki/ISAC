#!/usr/bin/env bash
# BIRD sender collection on the Spark: prep -> notes (vLLM) -> states (HF), gold check alongside.
# The state pass starts only after every note is written. Each stage skips finished work,
# so rerunning the same command resumes.
#
#   bash scripts/bird/run_collect.sh <run_name> [prep.py args, e.g. --splits dev --limit 32]
#
# Detached (survives closing the shell), log in interlat/logs/bird/collect_<run_name>.log:
#   setsid nohup bash scripts/bird/run_collect.sh full > interlat/logs/bird/collect_full.log 2>&1 &
set -euo pipefail
RUN=${1:?run name}; shift
RUN_DIR=data/bird/collect/$RUN                 # relative to /work/ISAC/interlat in the containers
VLLM_IMG=nvcr.io/nvidia/vllm:26.11-py3
S=/work/ISAC/scripts/bird
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }

stamp "prep $RUN $*"
docker exec interlat python $S/prep.py --run_dir "$RUN_DIR" "$@"

stamp "gold check (CPU, in the background)"
docker exec interlat python $S/gold_check.py --run_dir "$RUN_DIR" &
GOLD=$!

stamp "notes (vLLM)"
docker run --rm --name "bird-notes-$RUN" --gpus all --ipc=host \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" -v "$HOME/ISAC:/work/ISAC" \
  -w /work/ISAC/interlat "$VLLM_IMG" python $S/notes_vllm.py --run_dir "$RUN_DIR"

stamp "states (HF, after all notes)"
docker exec interlat python $S/states_hf.py --run_dir "$RUN_DIR"

wait "$GOLD"
stamp "done $RUN"
