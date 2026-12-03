#!/usr/bin/env bash
# Sampled repeats of the two main arms on the 134 unseen games (2026-12-02), run on the Spark in the container:
#   docker exec -d interlat bash /work/ISAC/interlat/logs/alfworld/rollout/seeds_t03_unseen.sh
# Checkpoint 500 of both hidden-goal actors, temperature 0.3, seeds 1-4, arms latent and text only.
# Two waves of 4 processes (seeds 1-2, then 3-4), so a first split-half (seed 1 vs seed 2) exists at half time.
# Results: results_alfworld/alfworld-4b-nogoal-{latent,text}-s1-500/unseen/{latent,text}-hidden_t03-s<seed>
# A rerun continues: rollout.sh skips finished games.
set -uo pipefail
cd /work/ISAC/interlat
L=logs/alfworld/rollout
ST=$L/seeds_t03_unseen.status
echo "$(date -u +%FT%TZ) start" >> $ST
for wave in "1 2" "3 4"; do
  pids=()
  for s in $wave; do
    for a in latent text; do
      AGENT=hidden_t03 SEED=$s bash /work/ISAC/scripts/alfworld/rollout.sh \
        runs/alfworld-4b-nogoal-$a-s1/checkpoint-500 unseen $a > $L/t03_$a-500_unseen_${a}_s$s.log 2>&1 &
      pids+=($!)
    done
  done
  fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  echo "$(date -u +%FT%TZ) wave [$wave] done, fail=$fail" >> $ST
done
echo "$(date -u +%FT%TZ) ALL DONE" >> $ST
