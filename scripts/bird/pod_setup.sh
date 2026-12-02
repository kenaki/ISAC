#!/usr/bin/env bash
# One-time setup on a RunPod pod (run from /workspace/ISAC after the upload, see POD.md).
# Builds the Python environment on the network volume, downloads the actor's base model and
# prints what the machine has. Safe to rerun.
set -euo pipefail
VENV=${VENV:-/workspace/venv}
export HF_HOME=${HF_HOME:-/workspace/hf}

if [ ! -x "$VENV/bin/python" ]; then
  python -m venv "$VENV" --system-site-packages      # keeps the template's torch + CUDA build
fi
source "$VENV/bin/activate"
pip install -q --upgrade pip
# the versions the Spark smoke test ran with (2026-11-30)
pip install -q "transformers==4.57.6" "deepspeed==0.19.9" "accelerate==1.15.0" "datasets==5.0.1" \
  "peft" "safetensors" "pandas" "pyarrow" "matplotlib" "psutil" "requests" "tensorboard"

python - <<'PY'
import os, shutil, torch, transformers, deepspeed, datasets
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| transformers", transformers.__version__,
      "| deepspeed", deepspeed.__version__, "| datasets", datasets.__version__)
n = torch.cuda.device_count()
print("GPUs:", n, [f"{torch.cuda.get_device_properties(i).name} {torch.cuda.get_device_properties(i).total_memory / 2**30:.0f} GiB" for i in range(n)])
ram, whose = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, "the whole machine"
# a pod may use less than its machine has (2026-12-01: this line said 2016 GiB, the machine's); its own limit:
for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
    try:
        v = open(p).read().strip()
        if v != "max" and int(v) / 2**30 < ram:
            ram, whose = int(v) / 2**30, "this pod's limit"
    except (OSError, ValueError):
        pass
free = shutil.disk_usage("/workspace").free / 2**30
print(f"RAM: {ram:.0f} GiB ({whose}; need about 40 GiB per GPU process) | free on /workspace: {free:.0f} GiB")
if 16 % (2 * max(n, 1)) != 0:
    print("WARNING: the trainer uses 2 examples per GPU; a global batch of 16 needs 1, 2, 4 or 8 GPUs")
if ram < 40 * n:
    print(f"WARNING: {ram:.0f} GiB RAM for {n} processes is short; each loads the full message set (30 GiB peak)")
PY
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-4B-Base'))"
# Build the message set's on-disk cache once, here, so the 8 training processes do not all build it at launch.
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BENCH=${BENCH:-bird}
if [ -f "$ROOT/interlat/data/$BENCH/train/full/hidden/data.parquet" ]; then
  # same folder and same relative path as training uses, so training finds this cache
  (cd "$ROOT/interlat" && python -c "
import sys; sys.path.insert(0, 'core_training')
from hidden_state_loader import HiddenStateLoader
L = HiddenStateLoader('data/$BENCH/train/full/hidden'); print('message set ready:', len(L.id_to_data), 'questions')" 2>&1 | tail -1)
else
  echo "NOTE: interlat/data/$BENCH/train/full is not uploaded yet; rerun this script after the upload"
fi
if [ "$BENCH" = bird ]; then echo "setup done; on the training pod next: PRICE=8.76 bash scripts/bird/pod_check.sh"
else echo "setup done; on the training pod next: GOAL=<visible|hidden> PRICE=8.76 bash scripts/$BENCH/pod.sh check"; fi
