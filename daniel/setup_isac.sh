
#!/bin/bash

# ============================================================
# ISAC Environment Setup
# Miniconda + Python + PyTorch + Dependencies + ALFWorld
# ============================================================

set -e

echo "================================================"
echo "          ISAC ENVIRONMENT SETUP"
echo "================================================"

# ------------------------------------------------------------
# 1. Define paths
# ------------------------------------------------------------

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INTERLAT_DIR="$REPO_ROOT/interlat"

echo "[INFO] Repository: $REPO_ROOT"
echo "[INFO] Interlat: $INTERLAT_DIR"

# ------------------------------------------------------------
# 2. Install Miniconda
# ------------------------------------------------------------

if [ ! -x "/root/miniconda3/bin/conda" ]; then
    echo "[INFO] Downloading Miniconda..."

    cd /root

    wget -O Miniconda3-latest-Linux-x86_64.sh \
        https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

    bash Miniconda3-latest-Linux-x86_64.sh -b -p /root/miniconda3

    /root/miniconda3/bin/conda init bash
else
    echo "[INFO] Miniconda already installed. Skipping."
fi

CONDA="/root/miniconda3/bin/conda"

# ------------------------------------------------------------
# 3. Accept Anaconda Terms of Service
# ------------------------------------------------------------

echo "[INFO] Accepting Anaconda Terms of Service..."

$CONDA tos accept --override-channels \
    --channel https://repo.anaconda.com/pkgs/main

$CONDA tos accept --override-channels \
    --channel https://repo.anaconda.com/pkgs/r

# ------------------------------------------------------------
# 4. Create Conda environment
# ------------------------------------------------------------

if ! $CONDA env list | grep -qE '^isac[[:space:]]'; then
    echo "[INFO] Creating ISAC Conda environment..."

    $CONDA create -n isac python=3.10 -y
else
    echo "[INFO] ISAC environment already exists. Skipping."
fi

# Use conda run so activation works inside this script.
PYTHON="$CONDA run -n isac python"

# ------------------------------------------------------------
# 5. Configure Hugging Face cache
# ------------------------------------------------------------

echo "[INFO] Configuring Hugging Face cache..."

mkdir -p /workspace/hf_cache

export HF_HOME=/workspace/hf_cache
export HF_HUB_CACHE=/workspace/hf_cache/hub
export TRANSFORMERS_CACHE=/workspace/hf_cache
export HF_DATASETS_CACHE=/workspace/hf_cache/datasets

mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE"

# Persist cache configuration for future terminal sessions.
for VAR in \
    'export HF_HOME=/workspace/hf_cache' \
    'export HF_HUB_CACHE=/workspace/hf_cache/hub' \
    'export TRANSFORMERS_CACHE=/workspace/hf_cache' \
    'export HF_DATASETS_CACHE=/workspace/hf_cache/datasets'
do
    grep -qxF "$VAR" /root/.bashrc || echo "$VAR" >> /root/.bashrc
done

# ------------------------------------------------------------
# 6. Install PyTorch
# ------------------------------------------------------------

echo "[INFO] Installing PyTorch..."

$PYTHON -m pip install \
    torch==2.4.1 torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu121

echo "[INFO] Checking GPU..."

$PYTHON -c "
import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
"

# ------------------------------------------------------------
# 7. Install Interlat dependencies
# ------------------------------------------------------------

echo "[INFO] Installing Interlat dependencies..."

cd "$INTERLAT_DIR"

grep -v "flash-attn" requirements.txt > /tmp/requirements-no-flash.txt

$PYTHON -m pip install -r /tmp/requirements-no-flash.txt

echo "[INFO] Installing Flash Attention..."

$PYTHON -m pip install flash-attn --no-build-isolation

# Pin project dependency versions.
echo "[INFO] Installing pinned package versions..."

$PYTHON -m pip install "transformers==4.46.3"

$PYTHON -m pip install \
    "datasets==3.1.0" \
    "huggingface_hub==0.26.2"

# ------------------------------------------------------------
# 8. Install ALFWorld
# ------------------------------------------------------------

echo "[INFO] Installing ALFWorld..."

$PYTHON -m pip install alfworld

echo "[INFO] Downloading ALFWorld environment data..."

cd "$INTERLAT_DIR"
$CONDA run -n isac alfworld-download

# ------------------------------------------------------------
# 9. Prepare dataset directories
# ------------------------------------------------------------

echo "[INFO] Preparing dataset directories..."

mkdir -p "$INTERLAT_DIR/data/datasets"

SOURCE_DATA="/workspace/datasets/alfworld/alfworld_sft.json"
DEST_DATA="$INTERLAT_DIR/data/datasets/alfworld_dataset.json"

if [ -f "$SOURCE_DATA" ]; then
    cp "$SOURCE_DATA" "$DEST_DATA"
    echo "[SUCCESS] ALFWorld dataset copied."
else
    echo "[WARNING] Source dataset not found: $SOURCE_DATA"
    echo "[WARNING] Copy it manually when available."
fi


# ------------------------------------------------------------
# 10. Create small test dataset
# ------------------------------------------------------------

echo "[INFO] Creating ALFWorld test dataset..."

mkdir -p "$INTERLAT_DIR/data/datasets"

SOURCE_DATA="/workspace/datasets/alfworld/alfworld_sft.json"
DEST_DATA="$INTERLAT_DIR/data/datasets/alfworld_dataset.json"
TEST_DATA="$INTERLAT_DIR/data/datasets/alfworld_test.json"

if [ ! -f "$SOURCE_DATA" ]; then
    echo "[ERROR] Original ALFWorld dataset not found:"
    echo "$SOURCE_DATA"
    exit 1
fi

cp "$SOURCE_DATA" "$DEST_DATA"

$PYTHON - <<'PY'
import json

source = "data/datasets/alfworld_dataset.json"
output = "data/datasets/alfworld_test.json"

with open(source, "r", encoding="utf-8") as f:
    dataset = json.load(f)

if len(dataset) < 2:
    raise ValueError("Dataset must contain at least two examples.")

with open(output, "w", encoding="utf-8") as f:
    json.dump(dataset[:2], f, ensure_ascii=False, indent=2)

print(f"Original examples: {len(dataset)}")
print(f"Test examples: 2")
print(f"Created: {output}")
PY

echo "[SUCCESS] ALFWorld test dataset prepared."

# ------------------------------------------------------------
# 11. Install Hugging Face transfer utility
# ------------------------------------------------------------

echo "[INFO] Installing hf_transfer..."

$PYTHON -m pip install hf_transfer

# ------------------------------------------------------------
# 12. Finish
# ------------------------------------------------------------

echo ""
echo "================================================"
echo "       ISAC SETUP COMPLETED"
echo "================================================"

echo ""
echo "Next steps:"
echo "1. Activate the environment:"
echo "   source /root/miniconda3/bin/activate isac"
echo ""
echo "2. Authenticate with Hugging Face:"
echo "   huggingface-cli login"
echo ""
echo "3. Navigate to Interlat:"
echo "   cd $INTERLAT_DIR"
echo ""
echo "4. Verify your installation:"
echo "   python -c 'import torch; print(torch.cuda.is_available())'"
echo ""
echo "================================================"
