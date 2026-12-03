#!/bin/bash
# ISAC gate labels on a RunPod pod: sampled rollouts for the switch gate's label table.
#   4 arms x 2 splits x 4 seeds = 32 jobs, spread round-robin over the pod's GPUs (8 per card on 4 cards).
#   Arms: latent (own message), latent_wrong (another task's message), cot42, cot43 (the two text actors).
#   Actor sampling at temperature 0.7 (--agent_config hidden); the sender's message is the stored one.
#
# Usage, on the pod:
#   bash gate_labels_runpod.sh <out_root> [extra main.py flags, e.g. --part_num 10 --part_idx 0]
# Layout it expects: /workspace/ISAC/{interlat,external/alfworld_data}, venv at /workspace/venv.
# Outputs: <out_root>/<arm>/seed<k>-<split>/<n>.json, logs in <out_root>/_logs, <out_root>/_logs/DONE at the end.
# Join results by the game path in each file's meta.error, never by <n>: the game order differs per machine.
# A job that died can be restarted by running this again: finished games are skipped and, with the
# per-game seed, the rest come out the same.

cd /workspace/ISAC/interlat || exit 1
export ALFWORLD_DATA=/workspace/ISAC/external/alfworld_data ALFWORLD_CACHE_PATH=/workspace/ISAC/external/alfworld_data
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/workspace/venv/bin/python

OUT=$1; shift
EXTRA=("$@")
NGPU=$(nvidia-smi -L | wc -l)
mkdir -p "$OUT/_logs"
rm -f "$OUT/_logs/DONE"

i=0
for arm in "latent alf-0.5b-ds none" "latent_wrong alf-0.5b-ds cross_task" "cot42 alf-0.5b-cot-s42 text" "cot43 alf-0.5b-cot-s43 text"; do
  read -r name run variant <<< "$arm"
  for split in dev test; do
    for seed in 1 2 3 4; do
      gpu=$((i % NGPU)); i=$((i + 1))
      # --loop '' must be typed literally: any non-empty value puts main.py in its endless retry loop
      CUDA_VISIBLE_DEVICES=$gpu $PY -u eval/alfworld/eval_agent/main.py --loop '' --agent_config hidden --seed "$seed" \
        --model_path "runs/$run/checkpoint-500" --dataset_path data/alfworld_eval --split "$split" --variants "$variant" \
        --output_path "$OUT/$name/seed$seed-$split" --trace "${EXTRA[@]}" > "$OUT/_logs/${name}_${split}_s$seed.log" 2>&1 &
    done
  done
done
echo "started $i jobs on $NGPU GPUs at $(date -u +%H:%M:%S)"
wait
echo "all jobs ended at $(date -u +%H:%M:%S)" | tee "$OUT/_logs/DONE"
