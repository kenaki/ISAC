#!/usr/bin/env bash
set -Eeuo pipefail

# Default locations are on the RunPod network volume. This intentionally does
# not read the previous ISAC checkpoint or hidden-state dataset.
MODEL="${MODEL:-meta-llama/Llama-3.2-3B-Instruct}"
RAW_DATA="${RAW_DATA:-/root/projects/ISAC/interlat/data/datasets/alfworld_dataset.json}"
ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
OUT="${OUT:-/workspace/checkpoints/alfworld_llama_baseline}"
DATA_OUT="${DATA_OUT:-/workspace/datasets/hidden_states/alfworld_llama_baseline}"
ALFWORLD_CACHE_PATH="${ALFWORLD_CACHE_PATH:-/root/.cache/alfworld}"
HF_HOME="${HF_HOME:-/workspace/huggingface-cache}"
PYTHON="${PYTHON:-python}"
mkdir -p "$OUT" "$DATA_OUT" "$HF_HOME"
export ALFWORLD_CACHE_PATH HF_HOME TRANSFORMERS_CACHE="$HF_HOME" HF_DATASETS_CACHE="$HF_HOME"

if [[ ! -f "$RAW_DATA" ]]; then
  echo "ERROR: ALFWorld demonstration JSON not found: $RAW_DATA" >&2
  exit 1
fi

echo "Model: $MODEL"
echo "Input demonstrations: $RAW_DATA"
echo "Models/checkpoints: $OUT"
echo "Collected hidden states: $DATA_OUT"
echo "ALFWorld environment cache: $ALFWORLD_CACHE_PATH"

# Pass --fresh only after confirming OUT and DATA_OUT are the intended volume paths.
if [[ "${1:-}" == "--fresh" ]]; then
  rm -rf -- "$OUT" "$DATA_OUT"
  mkdir -p "$OUT" "$DATA_OUT"
  shift
fi
if [[ $# -gt 0 ]]; then
  echo "Usage: bash daniel/run_baseline.sh [--fresh]" >&2
  exit 2
fi

"$PYTHON" "$ROOT/daniel/prepare_alfworld_data.py" --input "$RAW_DATA" --out-dir "$DATA_OUT"
"$PYTHON" "$ROOT/daniel/train_sft.py" --model "$MODEL" --data "$DATA_OUT/reasoning.jsonl" --output "$OUT/reasoning" --role reasoning
"$PYTHON" "$ROOT/daniel/train_sft.py" --model "$MODEL" --data "$DATA_OUT/actor.jsonl" --output "$OUT/actor" --role actor
"$PYTHON" "$ROOT/daniel/collect_reasoning_hidden.py" --model "$OUT/reasoning" --data "$DATA_OUT/reasoning.jsonl" --output "$DATA_OUT/hidden.jsonl"
"$PYTHON" "$ROOT/daniel/train_latent_adapter.py" --actor "$OUT/actor" --hidden-data "$DATA_OUT/hidden.jsonl" --actor-data "$DATA_OUT/actor.jsonl" --output "$OUT/adapter"
"$PYTHON" "$ROOT/daniel/eval_alfworld_baseline.py" --actor "$OUT/actor" --data "$DATA_OUT/actor.jsonl" --mode text --output "$OUT/eval_text.jsonl"
"$PYTHON" "$ROOT/daniel/eval_alfworld_baseline.py" --actor "$OUT/actor" --data "$DATA_OUT/actor.jsonl" --mode latent --hidden-data "$DATA_OUT/hidden.jsonl" --adapter "$OUT/adapter" --output "$OUT/eval_latent.jsonl"
