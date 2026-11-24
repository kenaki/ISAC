#!/bin/bash
# CE-margin actor (runs/alf-0.5b-cem), checkpoint-500: text, latent (none), another task's latent (one draw), no message, on the same 274 games.
# Sequential; ~15-25 min per run. Same harness settings as logs/eval_both500.sh and eval_both500_controls.sh.
cd /work/ISAC/interlat
run() {  # run <ckpt> <variant> <split> <outdir> [extra args]
  local ckpt=$1 v=$2 s=$3 out=$4; shift 4
  echo "=== $(date -u +%H:%M:%S) START $out ==="
  python -u eval/alfworld/eval_agent/main.py --loop '' --model_path runs/alf-0.5b-cem/$ckpt --dataset_path data/alfworld_eval \
    --split $s --variants $v --agent_config hidden_greedy --output_path $out --trace "$@"
  echo "=== $(date -u +%H:%M:%S) END $out: $(grep -l '"success": true' $out/*.json 2>/dev/null | wc -l) / $(ls $out/*.json 2>/dev/null | wc -l) ==="
}
for v in none cross_task text no_comm; do for s in dev test; do run checkpoint-500 $v $s logs/eval_cem500/$v-$s; done; done
echo "=== $(date -u +%H:%M:%S) ALL DONE ==="
