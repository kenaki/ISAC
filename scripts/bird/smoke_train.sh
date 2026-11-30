#!/usr/bin/env bash
# Short training test of one actor on the Spark (one GPU): batch 2 x 8 accumulation = the paper's
# global batch of 16, the recipe in scripts/bird/README.md. Run from the ISAC root on the Spark host.
#
#   bash scripts/bird/smoke_train.sh latent|text [data_dir] [steps]
#
# data_dir is relative to interlat/ (default data/bird/train/smoke1024, made by export_train.py).
# Output: interlat/runs/bird-4b-smoke-<arm>/, log interlat/logs/bird/smoke_<arm>.log,
# memory samples every 20 s in interlat/logs/bird/smoke_<arm>_mem.log.
# --save_only_model: the Trainer always writes a checkpoint at the end, and a DeepSpeed checkpoint copies the
# fp32 optimizer state to CPU memory. On the Spark that copy ran the machine out of memory (2026-11-30).
set -euo pipefail
ARM=${1:?latent or text}
DATA=${2:-data/bird/train/smoke1024}
STEPS=${3:-50}
MAXLEN=${MAXLEN:-448}      # every example is padded to this; the longest train conversation is 379 tokens
MEMFRAC=${MEMFRAC:-0.80}   # cap on GPU memory; without it the allocator takes all of the Spark's RAM
case $ARM in
  latent) EXTRA="--mix_order paper" ;;       # the paper's curriculum; released loss code
  text)   EXTRA="--baseline_mode cot" ;;     # the note as text in the slot, cross-entropy only
  *) echo "arm must be latent or text"; exit 1 ;;
esac
TAG=${TAG:-}                # optional suffix for the run and log names, e.g. TAG=-448
OUT=runs/bird-4b-smoke-$ARM$TAG
LOG=logs/bird/smoke_$ARM$TAG.log
HOSTLOGS=$HOME/ISAC/interlat/logs/bird

( while true; do
    echo "$(date -u +%T) $(free -m | awk '/Mem:/{print $3" MiB used, "$7" MiB available"}')"
    sleep 20
  done ) > "$HOSTLOGS/smoke_${ARM}${TAG}_mem.log" &
MEM=$!
trap 'kill $MEM 2>/dev/null || true' EXIT

echo "[$(date -u +%FT%TZ)] smoke $ARM: $STEPS steps on $DATA"
docker exec interlat bash -c "cd /work/ISAC/interlat && \
  ISAC_CUDA_MEM_FRACTION=$MEMFRAC PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.6 \
  torchrun --nproc_per_node=1 core_training/train.py --deepspeed ds_config.json --bf16 True \
  --model_name_or_path Qwen/Qwen3-4B-Base \
  --data_path $DATA/data.json --hidden_data $DATA/hidden --eval_ratio 0.05 \
  --output_dir $OUT --prepended_length 512 --prepended_learnable false --model_max_length $MAXLEN --save_only_model True \
  --max_steps $STEPS --per_device_train_batch_size 2 --per_device_eval_batch_size 2 \
  --gradient_accumulation_steps 8 --learning_rate 1e-5 --warmup_ratio 0.03 --weight_decay 0.0 \
  --gradient_checkpointing True --eval_steps $STEPS --save_steps 100000 --logging_steps 5 \
  --report_to tensorboard --dataloader_num_workers 0 --dataloader_pin_memory False $EXTRA > $LOG 2>&1" \
  && echo "[$(date -u +%FT%TZ)] smoke $ARM finished" \
  || echo "[$(date -u +%FT%TZ)] smoke $ARM FAILED, see interlat/$LOG"
