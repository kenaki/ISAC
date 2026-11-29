#!/usr/bin/env bash
# One-time setup, run from the repo root. Idempotent.
#   INSTALL=1 bash latcom/setup.sh                 # RunPod pod: also pip-installs latcom/requirements.txt
#   docker exec -w /work/ISAC interlat bash latcom/setup.sh      # the Spark container (packages are in the image)
# It clones LatentMAS (unmodified, pinned) into external/, and downloads the models and datasets named in
# CONFIG (default latcom/configs/paper.yaml) plus the small ones the smoke run uses.
# On a RunPod pod (RUNPOD_POD_ID is set) the Hugging Face cache goes to /workspace/hf, so it survives a pod
# stop; set HF_HOME yourself to put it elsewhere. Anywhere else the default cache is used.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
PY="${PY:-python}"
CONFIG="${CONFIG:-latcom/configs/paper.yaml}"
if [ -z "${HF_HOME:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ] && [ -d /workspace ]; then export HF_HOME=/workspace/hf; fi
[ -n "${HF_HOME:-}" ] && echo "Hugging Face cache: $HF_HOME"

if [ "${INSTALL:-0}" = "1" ]; then
  $PY -m pip install -q -r latcom/requirements.txt
fi

LMAS="${LATENTMAS_DIR:-$REPO/external/LatentMAS}"
COMMIT=9a9e4d331eb11430bd9e64754c6b252b06d73031
if [ ! -d "$LMAS/.git" ]; then
  git clone https://github.com/Gen-Verse/LatentMAS "$LMAS"
fi
git -C "$LMAS" fetch -q origin || true
git -C "$LMAS" checkout -q "$COMMIT"
echo "LatentMAS at $(git -C "$LMAS" rev-parse --short HEAD)"

CONFIG="$CONFIG" $PY - <<'PY'
import os
import yaml
from datasets import load_dataset
from huggingface_hub import snapshot_download

cfg = yaml.safe_load(open(os.environ["CONFIG"]))
smoke = yaml.safe_load(open("latcom/configs/smoke.yaml"))
models = {cfg["model"], cfg["data"]["rationale_model"], smoke["model"], smoke["data"]["rationale_model"]}
for m in sorted(models):
    print(m, "->", snapshot_download(m), flush=True)
for name, conf, splits in [("hotpotqa/hotpot_qa", "distractor", ("train", "validation")),
                           ("dgslibisey/MuSiQue", None, ("train", "validation")),
                           ("gsm8k", "main", ("test",))]:
    for s in splits:
        print(name, s, len(load_dataset(name, conf, split=s)), flush=True)
PY
echo "setup done"
