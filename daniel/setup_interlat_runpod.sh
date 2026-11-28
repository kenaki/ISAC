#!/usr/bin/env bash
set -Eeuo pipefail

# Recreate the ISAC/Interlat training environment on a RunPod Pod.
# This script only clones/builds the environment and does not start training.

REPO_URL="${REPO_URL:-https://github.com/kenaki/ISAC.git}"
REPO_BRANCH="${REPO_BRANCH:-main}"
WORKDIR="${WORKDIR:-/workspace/ISAC}"
VENV_DIR="${VENV_DIR:-/workspace/venvs/interlat}"
HF_HOME_DIR="${HF_HOME_DIR:-/workspace/huggingface-cache}"
PATCH_MODE="${PATCH_MODE:-none}" # none | paper | final
INSTALL_FLASH_ATTN="${INSTALL_FLASH_ATTN:-0}"
FORCE_RECLONE="0"

usage() {
  cat <<'USAGE'
Usage:
  bash setup_interlat_runpod.sh [options]

Options:
  --workdir PATH       Checkout location (default: /workspace/ISAC)
  --venv PATH          Python virtual environment (default: /workspace/venvs/interlat)
  --repo URL           Git repository to clone
  --branch NAME        Git branch to use (default: main)
  --hf-home PATH       Hugging Face cache location
  --patch MODE         Apply ISAC patches: none, paper, or final (default: none)
  --flash-attn         Also attempt to compile/install FlashAttention-2
  --force              Delete and recreate the checkout and virtual environment
  -h, --help           Show this help

Examples:
  bash setup_interlat_runpod.sh
  bash setup_interlat_runpod.sh --patch final
  bash setup_interlat_runpod.sh --branch main --force
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workdir) WORKDIR="$2"; shift 2 ;;
    --venv) VENV_DIR="$2"; shift 2 ;;
    --repo) REPO_URL="$2"; shift 2 ;;
    --branch) REPO_BRANCH="$2"; shift 2 ;;
    --hf-home) HF_HOME_DIR="$2"; shift 2 ;;
    --patch) PATCH_MODE="$2"; shift 2 ;;
    --flash-attn) INSTALL_FLASH_ATTN="1"; shift ;;
    --force) FORCE_RECLONE="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$PATCH_MODE" in
  none|paper|final) ;;
  *) echo "Invalid --patch value: $PATCH_MODE (use none, paper, or final)" >&2; exit 2 ;;
esac

fail() { echo "ERROR: $*" >&2; exit 1; }
info() { printf '\n[setup] %s\n' "$*"; }

command -v git >/dev/null || fail "git is required"

if [[ "$FORCE_RECLONE" == "1" ]]; then
  rm -rf "$WORKDIR" "$VENV_DIR"
fi

if [[ -d "$WORKDIR/.git" ]]; then
  info "Using existing checkout: $WORKDIR"
  git -C "$WORKDIR" remote set-url origin "$REPO_URL" || true
  git -C "$WORKDIR" fetch --depth=1 origin "$REPO_BRANCH"
  git -C "$WORKDIR" checkout "$REPO_BRANCH"
  git -C "$WORKDIR" reset --hard "origin/$REPO_BRANCH"
else
  mkdir -p "$(dirname "$WORKDIR")"
  info "Cloning $REPO_URL ($REPO_BRANCH)"
  git clone --depth=1 --branch "$REPO_BRANCH" --single-branch "$REPO_URL" "$WORKDIR"
fi

INTERLAT_DIR="$WORKDIR/interlat"
[[ -d "$INTERLAT_DIR" ]] || fail "Expected checkout directory not found: $INTERLAT_DIR"

if [[ "${EUID:-$(id -u)}" == "0" ]] || command -v apt-get >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    info "Installing system packages"
    export DEBIAN_FRONTEND=noninteractive
    apt-get update
    apt-get install -y --no-install-recommends git curl wget ca-certificates build-essential python3 python3-venv python3-pip ninja-build cmake
  fi
fi

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  for candidate in python3.11 python3.10 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then
      PYTHON_BIN="$(command -v "$candidate")"
      break
    fi
  done
fi
[[ -n "$PYTHON_BIN" ]] || fail "Python 3 was not found"

"$PYTHON_BIN" - <<'PY' || fail "Python 3.10 or newer is recommended"
import sys
if sys.version_info < (3, 10):
    raise SystemExit("Python 3.10+ required")
PY

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  info "Creating virtual environment with $PYTHON_BIN"
  mkdir -p "$(dirname "$VENV_DIR")"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip setuptools wheel packaging ninja

info "Installing PyTorch and training dependencies"
python -m pip install --upgrade torch torchvision torchaudio

INTERLAT_REQUIREMENTS="$INTERLAT_DIR/requirements.txt"
[[ -f "$INTERLAT_REQUIREMENTS" ]] || fail "Missing requirements file: $INTERLAT_REQUIREMENTS"

TEMP_REQUIREMENTS="$(mktemp)"
trap 'rm -f "$TEMP_REQUIREMENTS"' EXIT
grep -v -E '^flash-attn([<=>]|$)' "$INTERLAT_REQUIREMENTS" > "$TEMP_REQUIREMENTS"
python -m pip install -r "$TEMP_REQUIREMENTS"

# This repository is already an installable package, but editable installs are
# convenient because source changes and patches remain immediately visible.
python -m pip install -e "$INTERLAT_DIR"

if [[ "$INSTALL_FLASH_ATTN" == "1" ]]; then
  if command -v nvcc >/dev/null 2>&1 || [[ -d /usr/local/cuda ]]; then
    info "Attempting FlashAttention-2 install"
    python -m pip install --no-build-isolation flash-attn
  else
    echo "WARNING: CUDA toolkit/nvcc not found; skipping FlashAttention-2"
  fi
fi

if [[ "$PATCH_MODE" != "none" ]]; then
  [[ -f "$WORKDIR/patches/apply_spark_patches.sh" ]] || fail "Patch script not found"
  info "Applying $PATCH_MODE ISAC patch set"
  bash "$WORKDIR/patches/apply_spark_patches.sh" "--$PATCH_MODE"
fi

mkdir -p "$HF_HOME_DIR"
export HF_HOME="$HF_HOME_DIR"
export TRANSFORMERS_CACHE="$HF_HOME_DIR"
export HF_DATASETS_CACHE="$HF_HOME_DIR"

ENV_FILE="$WORKDIR/activate_interlat.sh"
cat > "$ENV_FILE" <<EOF
#!/usr/bin/env bash
source "$VENV_DIR/bin/activate"
export HF_HOME="$HF_HOME_DIR"
export TRANSFORMERS_CACHE="$HF_HOME_DIR"
export HF_DATASETS_CACHE="$HF_HOME_DIR"
cd "$INTERLAT_DIR"
EOF
chmod +x "$ENV_FILE"

info "Verifying installed environment"
python - <<'PY'
import importlib
import torch
import transformers
import accelerate
import deepspeed
import datasets

print(f"torch={torch.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
print(f"cuda_devices={torch.cuda.device_count()}")
print(f"transformers={transformers.__version__}")
print(f"accelerate={accelerate.__version__}")
print(f"deepspeed={deepspeed.__version__}")
print(f"datasets={datasets.__version__}")

for name in (
    "core_training.train",
    "core_training.hidden_model",
    "data_collection.collect_data",
):
    importlib.import_module(name)
PY

cat <<SUMMARY

========================================
Interlat setup complete
========================================
Checkout: $INTERLAT_DIR
Virtual environment: $VENV_DIR
Hugging Face cache: $HF_HOME_DIR
Patch mode: $PATCH_MODE

Activate:
  source $ENV_FILE

Verify the GPU:
  nvidia-smi
  python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.device_count())'

Training entry point:
  cd $INTERLAT_DIR
  python core_training/train.py --help

The repository quick-start demo:
  cd $INTERLAT_DIR
  bash scripts/quick_start.sh --task math

This script did not start a job or download a model.
SUMMARY
