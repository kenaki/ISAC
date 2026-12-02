#!/usr/bin/env bash
# Train one BIRD actor on all GPUs of this machine with the recipe in scripts/bird/README.md.
#
#   bash scripts/bird/pod_train.sh latent|text [seed]
#
# Env: STEPS (3000), RUN (<NAME>-<arm>-s<seed>), DATA (data/<BENCH>/train/full), EVAL_STEPS (250),
#      EVAL_RATIO (0.05) = the share of the examples held out for validation,
#      BS = examples per GPU (default 4 on 4 GPUs, else 2), MODEL (Qwen/Qwen3-4B-Base),
#      SAVE_STEPS (500), KEEP_ALL=1 to keep every checkpoint whole (about 18 GB each; default: only the
#      best one so far is kept, in one 9 GB copy, see prune_ckpts.py),
#      MEMFRAC to cap GPU memory per process (needed on the Spark only).
#      Other benches (scripts/alfworld/pod.sh sets these): BENCH (bird) names the data and log folders,
#      NAME (<BENCH>-4b) the run prefix, DATA_JSON (data.json) the conversation file, PREP (512) the
#      message slot, MAXLEN (448) the padded conversation length, KEEP_STEPS the checkpoints the pruner
#      must never remove (e.g. "1000 2000 3000"), TRIM=1 cuts each batch to its longest example
#      (ISAC_TRIM_PAD in core_training/data_processor.py; unset = every example padded to MAXLEN).
#      NO_DUMP=1 skips the print of every parameter's statistics every 50 steps (ISAC_NO_PARAM_DUMP in
#      core_training/callbacks.py). With Qwen3-4B each print stops training for about a minute: 60 of them
#      were 38% of the BIRD latent run and 54% of the text run. It only prints; unset = the released code.
#      NEED_GB = free disk the run must find before it starts (default: from the model size MODEL_GB (9)
#      and the number of checkpoints kept; 0 turns the test off).
# Check before a long run: bash scripts/bird/pod_check.sh
# (started with `python -m torch.distributed.run`, not `torchrun`: on a pod torchrun belongs to the system
# Python and would not see the packages pod_setup.sh installed)
#
# The global batch is always the paper's 16 = GPUs x BS x accumulation. 8 GPUs x 2 and 4 GPUs x 4 need
# no accumulation, so every example draws its mismatched latent from the 15 others, as in the paper.
# Fewer or smaller cards accumulate (the Spark: 1 x 2 x 8), and the pool shrinks to GPUs x BS - 1.
set -euo pipefail
ARM=${1:?latent or text}
SEED=${2:-1}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT/interlat"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f /workspace/venv/bin/activate ]; then source /workspace/venv/bin/activate; fi
[ -d /workspace/hf ] && export HF_HOME=${HF_HOME:-/workspace/hf}

STEPS=${STEPS:-3000}
BENCH=${BENCH:-bird}
NAME=${NAME:-$BENCH-4b}
RUN=${RUN:-$NAME-$ARM-s$SEED}
DATA=${DATA:-data/$BENCH/train/full}
DATA_JSON=${DATA_JSON:-data.json}
PREP=${PREP:-512}
MAXLEN=${MAXLEN:-448}
LOGS=logs/$BENCH
EVAL_STEPS=${EVAL_STEPS:-250}
SAVE_STEPS=${SAVE_STEPS:-500}
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
MODEL=${MODEL:-Qwen/Qwen3-4B-Base}
if [ -z "${BS:-}" ]; then if [ "$NGPU" -eq 4 ]; then BS=4; else BS=2; fi; fi
ACC=$(( 16 / (BS * NGPU) ))
if [ "$ACC" -lt 1 ] || [ $(( BS * NGPU * ACC )) -ne 16 ]; then echo "GPUs ($NGPU) x BS ($BS) must divide 16"; exit 1; fi
if [ "$STEPS" -lt "$EVAL_STEPS" ]; then EVAL_STEPS=$STEPS; SAVE_STEPS=$STEPS; fi
case $ARM in
  latent) EXTRA="--mix_order paper" ;;       # the paper's curriculum; released loss code
  text)   EXTRA="--baseline_mode cot" ;;     # the note as text in the slot, cross-entropy only
  *) echo "arm must be latent or text"; exit 1 ;;
esac
mkdir -p $LOGS runs
LOG=$LOGS/train_$RUN.log

# A save on a full disk kills the run, possibly at its last step. A checkpoint is written twice (the wrapper's
# pytorch_model.bin and the HF files) before the pruner drops the first copy, and the last step writes both
# once more into the run folder. So: the checkpoints that stay (the best one and KEEP_STEPS), one that is being
# written, and the final copies.
MODEL_GB=${MODEL_GB:-9}   # Qwen3-4B in bf16
if [ -z "${NEED_GB:-}" ]; then
  if [ -n "${KEEP_ALL:-}" ]; then NEED_GB=$(( 2 * MODEL_GB * (STEPS / SAVE_STEPS + 1) ))
  else NEED_GB=$(( MODEL_GB * ($(echo ${KEEP_STEPS:-} | wc -w) + 4) )); fi
fi
FREE_GB=$(df -BG --output=avail runs 2>/dev/null | tail -1 | tr -dc 0-9 || true)
if [ -n "$FREE_GB" ] && [ "$FREE_GB" -lt "$NEED_GB" ]; then
  echo "[$(date -u +%FT%TZ)] train $RUN FAILED before starting: $FREE_GB GB free under interlat/runs, the run needs about $NEED_GB GB. Free space (finished runs already copied to the Spark, runs/*.old-*) or set NEED_GB=0 to start anyway."
  exit 1
fi

# An earlier attempt of this run (failed or stopped) must not be mixed with the new one. Training starts again
# at step 0 (the checkpoints hold the weights only, so there is nothing to resume from), and the pruner would
# judge the new checkpoints by the old attempt's validation losses. Set the old folder and its log aside.
if ls -d "runs/$RUN"/checkpoint-* >/dev/null 2>&1; then
  OLD="runs/$RUN.old-$(date -u +%m%dT%H%M%S)"
  mv "runs/$RUN" "$OLD"
  echo "NOTE: runs/$RUN held checkpoints of an earlier attempt; moved to interlat/$OLD (delete it when it is not needed)"
fi
if [ -s "$LOG" ] && ! grep -q "'train_runtime'" "$LOG"; then mv "$LOG" "$LOG.failed-$(date -u +%m%dT%H%M%S)"; fi

ram() {  # "<used> used, <available> available" in MiB. In a container with a memory limit (a pod) these are the
         # limit's numbers: `free` shows the host machine there (2 TiB on the 2026-12-01 pod), not what the pod may use
  local lim="" cur=0 inact=0 g=/sys/fs/cgroup
  if [ -r $g/memory.max ] && [ "$(cat $g/memory.max)" != max ]; then                      # cgroup v2
    lim=$(cat $g/memory.max); cur=$(cat $g/memory.current)
    inact=$(awk '$1=="inactive_file"{print $2}' $g/memory.stat)
  elif [ -r $g/memory/memory.limit_in_bytes ] && [ "$(cat $g/memory/memory.limit_in_bytes)" -lt 1000000000000000 ]; then   # v1
    lim=$(cat $g/memory/memory.limit_in_bytes); cur=$(cat $g/memory/memory.usage_in_bytes)
    inact=$(awk '$1=="total_inactive_file"{print $2}' $g/memory/memory.stat)
  fi
  if [ -n "$lim" ]; then   # file cache that can be dropped does not count as used (as in `docker stats`)
    echo "$(( (cur - ${inact:-0}) / 1048576 )) used, $(( (lim - cur + ${inact:-0}) / 1048576 )) available (pod limit $(( lim / 1048576 )))"
  else
    free -m | awk '/Mem:/{print $3" used, "$7" available"}'
  fi
}
( while true; do
    echo "$(date -u +%T) gpu MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')| ram: $(ram)"
    sleep 30
  done ) > "$LOGS/train_${RUN}_mem.log" 2>&1 &
MEM=$!
PRUNE=
if [ -z "${KEEP_ALL:-}" ]; then   # while training: drop duplicate weights and checkpoints that are not the best so far
  # (its output goes nowhere: a `sleep` that outlives this script must not keep the caller's pipe open. With the
  # pipe inherited, pod_all.sh waited up to 2 minutes after every stage: 83 s between the two BIRD actors.)
  ( while true; do sleep 120; python "$ROOT/scripts/bird/prune_ckpts.py" "$RUN" >> "$LOGS/train_${RUN}_prune.log" 2>&1; done ) > /dev/null 2>&1 &
  PRUNE=$!
fi
trap 'kill $MEM $PRUNE 2>/dev/null || true' EXIT

echo "[$(date -u +%FT%TZ)] train $RUN: $ARM seed $SEED, $STEPS steps, $NGPU GPU(s) x $BS examples x $ACC accumulation, data $DATA/$DATA_JSON, slot $PREP, length $MAXLEN"
env ${MEMFRAC:+ISAC_CUDA_MEM_FRACTION=$MEMFRAC} ${TRIM:+ISAC_TRIM_PAD=$TRIM} ${NO_DUMP:+ISAC_NO_PARAM_DUMP=$NO_DUMP} \
ISAC_PER_DEVICE_BATCH=$BS PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.6 \
python -m torch.distributed.run --nproc_per_node="$NGPU" core_training/train.py --deepspeed ds_config.json --bf16 True \
  --model_name_or_path "$MODEL" \
  --data_path "$DATA/$DATA_JSON" --hidden_data "$DATA/hidden" --eval_ratio "${EVAL_RATIO:-0.05}" \
  --output_dir "runs/$RUN" --prepended_length "$PREP" --prepended_learnable false --model_max_length "$MAXLEN" \
  --max_steps "$STEPS" --per_device_train_batch_size "$BS" --per_device_eval_batch_size 2 \
  --gradient_accumulation_steps "$ACC" --learning_rate 1e-5 --warmup_ratio 0.03 --weight_decay 0.0 \
  --gradient_checkpointing True --eval_steps "$EVAL_STEPS" --save_steps "$SAVE_STEPS" --save_only_model True \
  --save_total_limit 20 --logging_steps 10 --seed "$SEED" --report_to tensorboard \
  --dataloader_num_workers 0 --dataloader_pin_memory False $EXTRA > "$LOG" 2>&1 \
  || { echo "[$(date -u +%FT%TZ)] train $RUN FAILED, see interlat/$LOG"; exit 1; }

if [ -z "${KEEP_ALL:-}" ]; then
  kill $PRUNE 2>/dev/null || true
  python "$ROOT/scripts/bird/prune_ckpts.py" "$RUN" --final | tee -a "$LOGS/train_${RUN}_prune.log"
fi
grep -E "ISAC peak GPU memory|'train_runtime'" "$LOG" | sed -E 's/^ +//' | cut -c1-200 || true
echo "[$(date -u +%FT%TZ)] train $RUN finished; checkpoints: $(ls -d runs/$RUN/checkpoint-* 2>/dev/null | wc -l), size $(du -sh runs/$RUN | cut -f1)"
