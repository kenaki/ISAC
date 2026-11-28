#!/usr/bin/env bash
set -Eeuo pipefail

# Train Interlat on a RunPod Pod after setup_interlat_runpod.sh has completed.
# Default task: MATH. No manually prepared training JSON is required for MATH;
# this script collects hidden states and builds the training file automatically.

WORKDIR="${WORKDIR:-/workspace/ISAC}"
VENV_DIR="${VENV_DIR:-/workspace/venvs/interlat}"
HF_HOME_DIR="${HF_HOME_DIR:-/workspace/huggingface-cache}"
TASK="math"
MODEL="Qwen/Qwen2.5-0.5B-Instruct"
TENSOR_DTYPE="bfloat16"
EPOCHS="3"
PREPENDED_LENGTH="1024"
MODEL_MAX_LENGTH="2880"
GRAD_ACCUM="8"
LEARNING_RATE="1e-5"
WARMUP_RATIO="0.03"
OUTPUT_DIR=""
TRAIN_HIDDEN_DATA=""
ALFWORLD_DATASET=""
SKIP_COLLECTION="0"
SKIP_BUILD_TRAIN="0"
DRY_RUN="0"

usage() {
  cat <<'USAGE'
Usage:
  bash train_interlat_runpod.sh [options]

Run this after setup_interlat_runpod.sh:
  source /workspace/ISAC/activate_interlat.sh
  bash train_interlat_runpod.sh

Options:
  --workdir PATH            ISAC checkout (default: /workspace/ISAC)
  --venv PATH               Virtual environment (default: /workspace/venvs/interlat)
  --hf-home PATH            Hugging Face cache (default: /workspace/huggingface-cache)
  --task TASK               math or alfworld (default: math)
  --model NAME              Hugging Face model ID (default: Qwen/Qwen2.5-0.5B-Instruct)
  --dtype NAME              float32, float16, or bfloat16 (default: bfloat16)
  --epochs NUM              Training epochs (default: 3)
  --prepended-length NUM    Hidden-state sequence length (default: 1024)
  --model-max-length NUM    Maximum model length (default: 2880)
  --grad-accum NUM          Gradient accumulation steps (default: 8)
  --learning-rate NUM       Learning rate (default: 1e-5)
  --warmup-ratio NUM        Learning-rate warmup ratio (default: 0.03)
  --output-dir PATH         Training output directory
  --hidden-data PATH        Existing collected hidden-state directory
  --alfworld-dataset PATH   ALFWorld source JSON; required for --task alfworld
  --skip-collection         Use existing hidden-state data
  --skip-build-train        Use existing training JSON instead of rebuilding it
  --dry-run                 Print commands without running them
  -h, --help                Show this help

MATH example:
  bash train_interlat_runpod.sh --epochs 3 --output-dir /workspace/ISAC/runs/math-0.5b

ALFWorld example:
  bash train_interlat_runpod.sh --task alfworld \
    --alfworld-dataset /workspace/ISAC/interlat/data/datasets/alfworld_dataset.json

This script does not evaluate the trained model. It collects data, builds the
training JSON, and launches core_training/train.py.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workdir) WORKDIR="$2"; shift 2 ;;
    --venv) VENV_DIR="$2"; shift 2 ;;
    --hf-home) HF_HOME_DIR="$2"; shift 2 ;;
    --task) TASK="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --dtype) TENSOR_DTYPE="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --prepended-length) PREPENDED_LENGTH="$2"; shift 2 ;;
    --model-max-length) MODEL_MAX_LENGTH="$2"; shift 2 ;;
    --grad-accum) GRAD_ACCUM="$2"; shift 2 ;;
    --learning-rate) LEARNING_RATE="$2"; shift 2 ;;
    --warmup-ratio) WARMUP_RATIO="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --hidden-data) TRAIN_HIDDEN_DATA="$2"; shift 2 ;;
    --alfworld-dataset) ALFWORLD_DATASET="$2"; shift 2 ;;
    --skip-collection) SKIP_COLLECTION="1"; shift ;;
    --skip-build-train) SKIP_BUILD_TRAIN="1"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$TASK" in
  math|alfworld) ;;
  *) echo "Invalid --task value: $TASK (use math or alfworld)" >&2; exit 2 ;;
esac

case "$TENSOR_DTYPE" in
  float32|float16|bfloat16) ;;
  *) echo "Invalid --dtype value: $TENSOR_DTYPE" >&2; exit 2 ;;
esac

fail() { echo "ERROR: $*" >&2; exit 1; }
info() { printf '\n[train] %s\n' "$*"; }
run() {
  printf ' +'; printf ' %q' "$@"; printf '\n'
  if [[ "$DRY_RUN" == "0" ]]; then "$@"; fi
}

ACTIVATE_FILE="$WORKDIR/activate_interlat.sh"
INTERLAT_DIR="$WORKDIR/interlat"

if [[ -f "$ACTIVATE_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$ACTIVATE_FILE"
elif [[ -x "$VENV_DIR/bin/python" ]]; then
  source "$VENV_DIR/bin/activate"
else
  fail "Run setup_interlat_runpod.sh first; missing $ACTIVATE_FILE and $VENV_DIR/bin/python"
fi

mkdir -p "$HF_HOME_DIR"
export HF_HOME="$HF_HOME_DIR"
export TRANSFORMERS_CACHE="$HF_HOME_DIR"
export HF_DATASETS_CACHE="$HF_HOME_DIR"

cd "$INTERLAT_DIR" || fail "Missing Interlat checkout: $INTERLAT_DIR"
[[ -f "core_training/train.py" ]] || fail "Not an Interlat checkout: $INTERLAT_DIR"

if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="$WORKDIR/runs/${TASK}-0.5b"
fi
mkdir -p "$OUTPUT_DIR"

if [[ -z "$TRAIN_HIDDEN_DATA" ]]; then
  TRAIN_HIDDEN_DATA="$INTERLAT_DIR/data/${TASK}_train"
fi
TRAIN_JSON="$INTERLAT_DIR/data/${TASK}_train.json"

if [[ "$TASK" == "alfworld" ]]; then
  if [[ -z "$ALFWORLD_DATASET" ]]; then
    ALFWORLD_DATASET="$INTERLAT_DIR/data/datasets/alfworld_dataset.json"
  fi
  if [[ "$SKIP_COLLECTION" == "0" && ! -f "$ALFWORLD_DATASET" ]]; then
    fail "ALFWorld dataset JSON not found: $ALFWORLD_DATASET"
  fi
fi

info "Task: $TASK"
info "Model: $MODEL"
info "Hidden-state data: $TRAIN_HIDDEN_DATA"
info "Training JSON: $TRAIN_JSON"
info "Output: $OUTPUT_DIR"

if [[ "$SKIP_COLLECTION" == "0" ]]; then
  if [[ "$TASK" == "math" ]]; then
    run python data_collection/collect_data.py math \
      --model_path "$MODEL" \
      --torch_dtype "$TENSOR_DTYPE" \
      --mode train \
      --subjects algebra counting_and_probability geometry intermediate_algebra number_theory prealgebra precalculus \
      --temperature 0.8 \
      --max_new_tokens 1024 \
      --output_dir "$TRAIN_HIDDEN_DATA" \
      --verbose
  else
    run python data_collection/collect_data.py alfworld \
      --dataset_path "$ALFWORLD_DATASET" \
      --model_path "$MODEL" \
      --torch_dtype "$TENSOR_DTYPE" \
      --output_dir "$TRAIN_HIDDEN_DATA" \
      --temperature 0.7 \
      --max_new_tokens 1500 \
      --verbose
  fi
fi

if [[ "$SKIP_BUILD_TRAIN" == "0" ]]; then
  if [[ "$TASK" == "math" ]]; then
    run python "$WORKDIR/scripts/interlat_math.py" build-train \
      --hidden_data "$TRAIN_HIDDEN_DATA" \
      --out "$TRAIN_JSON"
  else
    info "Building ALFWorld training JSON from the collected hidden-state dataset"
    if [[ "$DRY_RUN" == "0" ]]; then
      python - "$TRAIN_HIDDEN_DATA" "$TRAIN_JSON" <<'PY'
import json
import sys
from pathlib import Path

from datasets import load_dataset, load_from_disk

hidden_dir = Path(sys.argv[1])
output_path = Path(sys.argv[2])

if (hidden_dir / "hf_dataset").is_dir():
    ds = load_from_disk(str(hidden_dir / "hf_dataset"))
elif (hidden_dir / "dataset_info.json").exists() or (hidden_dir / "state.json").exists():
    ds = load_from_disk(str(hidden_dir))
elif (hidden_dir / "data.parquet").is_file():
    ds = load_dataset("parquet", data_files=str(hidden_dir / "data.parquet"), split="train")
else:
    raise SystemExit(f"Cannot find a supported hidden-state dataset under {hidden_dir}")

rows = []
for index, row in enumerate(ds):
    task_id = str(row.get("task_id") or row.get("id") or index)
    task = str(row.get("task") or "Solve the task.")
    plan = str(row.get("plan") or "Use the latent plan to solve the task.")
    rows.append({
        "id": task_id,
        "conversations": [
            {"from": "human", "value": "You are solving an interactive reasoning task."},
            {"from": "gpt", "value": "I will use the latent communication to help solve it."},
            {"from": "human", "value": task},
            {"from": "gpt", "value": plan},
        ],
    })

if not rows:
    raise SystemExit("Hidden-state dataset is empty; cannot build training data.")

output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
print(f"Wrote {len(rows)} training examples to {output_path}")
PY
    else
      printf ' + python - [build ALFWorld training JSON]\n'
    fi
fi

[[ -f "$TRAIN_JSON" ]] || {
  if [[ "$DRY_RUN" == "1" ]]; then
    info "Dry run: the training JSON is generated above"
  else
    fail "Training JSON was not created: $TRAIN_JSON"
  fi
}

info "Starting training"
run env PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True,garbage_collection_threshold:0.6' \
  python core_training/train.py \
  --model_name_or_path "$MODEL" \
  --data_path "$TRAIN_JSON" \
  --hidden_data "$TRAIN_HIDDEN_DATA" \
  --output_dir "$OUTPUT_DIR" \
  --prepended_length "$PREPENDED_LENGTH" \
  --model_max_length "$MODEL_MAX_LENGTH" \
  --num_train_epochs "$EPOCHS" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --learning_rate "$LEARNING_RATE" \
  --warmup_ratio "$WARMUP_RATIO" \
  --eval_steps 500 \
  --save_steps 500 \
  --save_total_limit 2 \
  --report_to none \
  --dataloader_num_workers 0 \
  --dataloader_pin_memory False

if [[ "$DRY_RUN" == "0" ]]; then
  cat <<SUMMARY

========================================
Interlat training finished
========================================
Task: $TASK
Checkpoint: $OUTPUT_DIR
Training JSON: $TRAIN_JSON
Hidden-state data: $TRAIN_HIDDEN_DATA

Run nvidia-smi and inspect the output directory for checkpoints.
SUMMARY
fi
