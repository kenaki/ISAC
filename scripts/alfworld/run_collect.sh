#!/usr/bin/env bash
# ALFWorld sender collection on the Spark (Qwen3-4B): prep -> plans (vLLM) -> states (HF).
# Stages 2 and 3 are the BIRD scripts; the state pass starts only after every plan is written.
# Each stage skips finished work, so rerunning the same command resumes.
#
#   bash scripts/alfworld/run_collect.sh <run_name> [prep.py args, e.g. --limit 8]
#
# Detached, log in interlat/logs/alfworld/collect_<run_name>.log:
#   setsid nohup bash scripts/alfworld/run_collect.sh full > interlat/logs/alfworld/collect_full.log 2>&1 &
#
# MEM = share of the Spark's memory vLLM may take (default 0.3, about 36 GB; the prompts are short).
set -euo pipefail
RUN=${1:?run name}; shift
RUN_DIR=data/alfworld/collect/$RUN             # relative to /work/ISAC/interlat in the containers
VLLM_IMG=nvcr.io/nvidia/vllm:26.11-py3
S=/work/ISAC/scripts
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }

stamp "prep $RUN $*"
docker exec interlat python $S/alfworld/prep.py --run_dir "$RUN_DIR" "$@"

stamp "plans (vLLM)"
docker run --rm --name "alf-notes-$RUN" --gpus all --ipc=host \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" -v "$HOME/ISAC:/work/ISAC" \
  -w /work/ISAC/interlat "$VLLM_IMG" python $S/bird/notes_vllm.py --run_dir "$RUN_DIR" --mem "${MEM:-0.3}"

stamp "states (HF, after all plans)"
docker exec interlat python $S/bird/states_hf.py --run_dir "$RUN_DIR" --no_reuse_prefix

stamp "done $RUN"
