#!/usr/bin/env bash
# Train one BIRD actor on all GPUs of this machine with the recipe in scripts/bird/README.md.
#
#   bash scripts/bird/pod_train.sh latent|text [seed]
#
# Env: STEPS (3000), RUN (bird-4b-<arm>-s<seed>), DATA (data/bird/train/full), EVAL_STEPS (250),
#      SAVE_STEPS (500), KEEP_BIN=1 to keep the duplicate pytorch_model.bin in every checkpoint,
#      MEMFRAC to cap GPU memory per process (needed on the Spark only).
# 5-step check before a long run:  STEPS=5 RUN=check-latent bash scripts/bird/pod_train.sh latent
#
# The trainer forces 2 examples per GPU, so the paper's global batch of 16 is 8 GPUs with no
# accumulation; with 4, 2 or 1 GPUs the script accumulates 2, 4 or 8 steps.
set -euo pipefail
ARM=${1:?latent or text}
SEED=${2:-1}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT/interlat"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f /workspace/venv/bin/activate ]; then source /workspace/venv/bin/activate; fi
[ -d /workspace/hf ] && export HF_HOME=${HF_HOME:-/workspace/hf}

STEPS=${STEPS:-3000}
RUN=${RUN:-bird-4b-$ARM-s$SEED}
DATA=${DATA:-data/bird/train/full}
EVAL_STEPS=${EVAL_STEPS:-250}
SAVE_STEPS=${SAVE_STEPS:-500}
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
ACC=$(( 16 / (2 * NGPU) ))
if [ $(( 2 * NGPU * ACC )) -ne 16 ]; then echo "need 1, 2, 4 or 8 GPUs for a global batch of 16, found $NGPU"; exit 1; fi
if [ "$STEPS" -lt "$EVAL_STEPS" ]; then EVAL_STEPS=$STEPS; SAVE_STEPS=$STEPS; fi
case $ARM in
  latent) EXTRA="--mix_order paper" ;;       # the paper's curriculum; released loss code
  text)   EXTRA="--baseline_mode cot" ;;     # the note as text in the slot, cross-entropy only
  *) echo "arm must be latent or text"; exit 1 ;;
esac
mkdir -p logs/bird
LOG=logs/bird/train_$RUN.log
( while true; do
    echo "$(date -u +%T) gpu MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')| ram: $(free -m | awk '/Mem:/{print $3" used, "$7" available"}')"
    sleep 30
  done ) > "logs/bird/train_${RUN}_mem.log" &
MEM=$!
trap 'kill $MEM 2>/dev/null || true' EXIT

echo "[$(date -u +%FT%TZ)] train $RUN: $ARM seed $SEED, $STEPS steps, $NGPU GPU(s) x 2 examples x $ACC accumulation, data $DATA"
${MEMFRAC:+env ISAC_CUDA_MEM_FRACTION=$MEMFRAC} \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.6 \
torchrun --nproc_per_node="$NGPU" core_training/train.py --deepspeed ds_config.json --bf16 True \
  --model_name_or_path Qwen/Qwen3-4B-Base \
  --data_path "$DATA/data.json" --hidden_data "$DATA/hidden" --eval_ratio 0.05 \
  --output_dir "runs/$RUN" --prepended_length 512 --prepended_learnable false --model_max_length 448 \
  --max_steps "$STEPS" --per_device_train_batch_size 2 --per_device_eval_batch_size 2 \
  --gradient_accumulation_steps "$ACC" --learning_rate 1e-5 --warmup_ratio 0.03 --weight_decay 0.0 \
  --gradient_checkpointing True --eval_steps "$EVAL_STEPS" --save_steps "$SAVE_STEPS" --save_only_model True \
  --save_total_limit 20 --logging_steps 10 --seed "$SEED" --report_to tensorboard \
  --dataloader_num_workers 0 --dataloader_pin_memory False $EXTRA > "$LOG" 2>&1 \
  || { echo "[$(date -u +%FT%TZ)] train $RUN FAILED, see interlat/$LOG"; exit 1; }

# each checkpoint holds the weights twice: pytorch_model.bin (the wrapper's state) and the HF-format files
# the scoring script reads. Drop the first unless asked to keep it.
if [ -z "${KEEP_BIN:-}" ]; then
  for c in "runs/$RUN"/checkpoint-*; do
    if ls "$c"/model*.safetensors >/dev/null 2>&1 && [ -f "$c/hidden_mha_state.pt" ]; then rm -f "$c/pytorch_model.bin"; fi
  done
fi
grep -E "ISAC peak GPU memory|'train_runtime'" "$LOG" | sed -E 's/^ +//' | cut -c1-200 || true
echo "[$(date -u +%FT%TZ)] train $RUN finished; checkpoints: $(ls -d runs/$RUN/checkpoint-* 2>/dev/null | wc -l), size $(du -sh runs/$RUN | cut -f1)"
