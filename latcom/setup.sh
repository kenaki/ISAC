#!/usr/bin/env bash
# One-time setup, run inside the container from /work/ISAC:
#   docker exec -w /work/ISAC interlat bash latcom/setup.sh
# Idempotent: clones LatentMAS (unmodified, pinned) and pre-downloads models and GSM8K.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LMAS="${LATENTMAS_DIR:-$REPO/external/LatentMAS}"
COMMIT=9a9e4d331eb11430bd9e64754c6b252b06d73031
if [ ! -d "$LMAS/.git" ]; then
  git clone https://github.com/Gen-Verse/LatentMAS "$LMAS"
fi
git -C "$LMAS" fetch -q origin || true
git -C "$LMAS" checkout -q "$COMMIT"
echo "LatentMAS at $(git -C "$LMAS" rev-parse --short HEAD)"
python - <<'PY'
from huggingface_hub import snapshot_download
from datasets import load_dataset
for m in ["Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-4B-Base"]:
    print(m, snapshot_download(m))
load_dataset("gsm8k", "main", split="test")
print("gsm8k ok")
PY
