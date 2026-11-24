#!/bin/bash
# Waits for text actor B (runs/alf-0.5b-cot-s43) to finish training, then rolls it out on the 274 eval games
# (text variant, same settings as logs/eval_cot500_s42) and pairs the per-game results.
# Result table: logs/pair_cot_actors.txt   Progress of this script: logs/after_cot_s43.log
cd /work/ISAC/interlat
RUN=runs/alf-0.5b-cot-s43
OUT=logs/pair_cot_actors.txt

echo "=== $(date -u '+%F %T') waiting for the training run to end ==="
while pgrep -f "output_dir $RUN" > /dev/null; do sleep 60; done
echo "=== $(date -u '+%F %T') training process gone ==="

if [ ! -f $RUN/checkpoint-500/model.safetensors ] || ! grep -q "Training completed" logs/train_alf_cot_s43.log; then
  echo "STOPPED $(date -u '+%F %T'): training did not finish cleanly (no checkpoint-500 or no 'Training completed'). No rollout was run." | tee $OUT
  exit 1
fi

for s in dev test; do
  echo "=== $(date -u '+%T') START text-$s ==="
  python -u eval/alfworld/eval_agent/main.py --loop "" --model_path $RUN/checkpoint-500 --dataset_path data/alfworld_eval \
    --split $s --variants text --agent_config hidden_greedy --output_path logs/eval_cot500_s43/text-$s --trace \
    > logs/eval_cot500_s43_$s.log 2>&1
  echo "=== $(date -u '+%T') END text-$s: $(grep -l '"success": true' logs/eval_cot500_s43/text-$s/*.json 2>/dev/null | wc -l) / $(ls logs/eval_cot500_s43/text-$s/*.json 2>/dev/null | wc -l) ==="
done

python logs/pair_cot_actors.py > $OUT 2>&1
echo "=== $(date -u '+%F %T') ALL DONE, results in $OUT ==="
