#!/bin/bash
# Eval-only follow-ups to the checkpoint-500 rollout eval (2026-11-09). Sequential; ~15-25 min per run.
cd /work/ISAC/interlat
run() {  # run <ckpt> <variant> <split> <outdir> [extra args]
  local ckpt=$1 v=$2 s=$3 out=$4; shift 4
  echo "=== $(date -u +%H:%M:%S) START $out ==="
  python -u eval/alfworld/eval_agent/main.py --loop '' --model_path runs/alf-0.5b-ds/$ckpt --dataset_path data/alfworld_eval \
    --split $s --variants $v --agent_config hidden_greedy --output_path $out --trace "$@"
  echo "=== $(date -u +%H:%M:%S) END $out: $(grep -l '"success": true' $out/*.json 2>/dev/null | wc -l) / $(ls $out/*.json 2>/dev/null | wc -l) ==="
}
# A. checkpoint-500: two more cross-task draws, then the paper's noise and rotation controls
for r in r2 r3; do for s in dev test; do run checkpoint-500 cross_task $s logs/eval_ds500/cross_task_$r-$s; done; done
for s in dev test; do run checkpoint-500 noised    $s logs/eval_ds500/noised-$s --noise_std 1.0; done
for s in dev test; do run checkpoint-500 randomrot $s logs/eval_ds500/randomrot-$s; done
# B. checkpoints 250 and 1000: latent and cross-task
for c in 250 1000; do for v in none cross_task; do for s in dev test; do run checkpoint-$c $v $s logs/eval_ds$c/$v-$s; done; done; done
echo "=== $(date -u +%H:%M:%S) ALL DONE ==="
