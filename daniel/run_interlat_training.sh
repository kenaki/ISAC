#!/usr/bin/env bash
set -Eeuo pipefail

# One-command MATH training launcher for Interlat on a RunPod Pod.
# Prerequisite: setup_interlat_runpod.sh has already been run.

WORKDIR="${WORKDIR:-/workspace/ISAC}"
ACTIVATE_FILE="$WORKDIR/activate_interlat.sh"
INTERLAT_DIR="$WORKDIR/interlat"
OUTPUT_DIR="${OUTPUT_DIR:-$WORKDIR/runs/math-0.5b}"
HIDDEN_DATA="${HIDDEN_DATA:-$INTERLAT_DIR/data/math_train}"
TRAIN_JSON="${TRAIN_JSON:-$INTERLAT_DIR/data/math_train.json}"
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"

for arg in "$@"; do
  case "$arg" in
    --help|-h)
      cat <<'HELP'
Run this after setup_interlat_runpod.sh:
  bash /workspace/setup_interlat_runpod.sh
  bash /workspace/ISAC/daniel/run_interlat_training.sh

Environment overrides:
  WORKDIR=/workspace/ISAC
  OUTPUT_DIR=/workspace/ISAC/runs/math-0.5b
  HIDDEN_DATA=/workspace/ISAC/interlat/data/math_train
  TRAIN_JSON=/workspace/ISAC/interlat/data/math_train.json
  MODEL=Qwen/Qwen2.5-0.5B-Instruct

The script:
  1. Activates the setup virtual environment.
  2. Downloads/uses Qwen and the MATH dataset.
  3. Collects sender hidden states.
  4. Builds the four-turn training JSON.
  5. Starts training.
HELP
      exit 0
      ;;
  esac
done

if [[ ! -f "$ACTIVATE_FILE" ]]; then
  echo "ERROR: setup has not created $ACTIVATE_FILE" >&2
  echo "Run setup_interlat_runpod.sh first." >&2
  exit 1
fi

source "$ACTIVATE_FILE"
cd "$INTERLAT_DIR"

mkdir -p "$(dirname "$OUTPUT_DIR")" "$INTERLAT_DIR/data"

if [[ -d "$HIDDEN_DATA" ]]; then
  echo "Using existing hidden-state data: $HIDDEN_DATA"
else
  echo "Collecting MATH hidden states..."
  python data_collection/collect_data.py math \
    --model_path "$MODEL" \
    --torch_dtype bfloat16 \
    --mode train \
    --subjects algebra counting_and_probability geometry intermediate_algebra number_theory prealgebra precalculus \
    --temperature 0.8 \
    --max_new_tokens 1024 \
    --output_dir "$HIDDEN_DATA" \
    --verbose
fi

echo "Building training JSON..."
python "$WORKDIR/scripts/interlat_math.py" build-train \
  --hidden_data "$HIDDEN_DATA" \
  --out "$TRAIN_JSON"

echo "Starting Interlat MATH training..."
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True,garbage_collection_threshold:0.6' \
python core_training/train.py \
  --model_name_or_path "$MODEL" \
  --data_path "$TRAIN_JSON" \
  --hidden_data "$HIDDEN_DATA" \
  --output_dir "$OUTPUT_DIR" \
  --prepended_length 1024 \
  --model_max_length 2880 \
  --num_train_epochs 3 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-5 \
  --warmup_ratio 0.03 \
  --eval_steps 500 \
  --save_steps 500 \
  --save_total_limit 2 \
  --report_to none \
  --dataloader_num_workers 0 \
  --dataloader_pin_memory False

cat <<SUMMARY

========================================
Interlat MATH training complete
========================================
Checkpoint: $OUTPUT_DIR
Training JSON: $TRAIN_JSON
Hidden-state data: $HIDDEN_DATA
SUMMARY
