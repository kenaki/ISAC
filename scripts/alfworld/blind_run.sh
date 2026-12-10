#!/usr/bin/env bash
# The 790 blind games (blind_games.py), end to end on the Spark host. Run from the ISAC root, after
#   docker exec interlat python /work/ISAC/scripts/alfworld/blind_games.py list
#   docker exec interlat python /work/ISAC/scripts/alfworld/blind_games.py texts
#
#   bash scripts/alfworld/blind_run.sh collect   sender plans and states for the 790 games (GPU, about 1 h)
#   bash scripts/alfworld/blind_run.sh export    the three chunks' message files (CPU, 1 min)
#   bash scripts/alfworld/blind_run.sh check     prompt check on all 790 games, the two arms played (CPU, 30 min)
#   bash scripts/alfworld/blind_run.sh smoke     5 games of blind0 per arm into results_alfworld/_smoke (GPU)
#   bash scripts/alfworld/blind_run.sh play      detached: the 3 chunks in turn, latent and text side by side (GPU, about 14 h)
#   bash scripts/alfworld/blind_run.sh status    games played and won so far, and whether anything is running
#   bash scripts/alfworld/blind_run.sh wait      returns when no rollout process is left
#
# Every stage skips finished work, so a stage that was interrupted is simply run again.
# Settings: checkpoint 500 of both hidden-goal actors, greedy, seed 0, plan 0 as the message (the settings of
# the greedy plays on seen and unseen). STEP=250|1000 plays another checkpoint.
set -euo pipefail
cd "$(dirname "$0")/../.."
S=/work/ISAC/scripts/alfworld
STEP=${STEP:-500}
LAT=runs/alfworld-4b-nogoal-latent-s1/checkpoint-$STEP
TXT=runs/alfworld-4b-nogoal-text-s1/checkpoint-$STEP
LOGS=logs/alfworld/rollout/blind
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }

case ${1:?stage} in
collect)
  mkdir -p interlat/logs/alfworld
  bash scripts/alfworld/run_collect.sh blind --splits validation left_out_train valid_train ;;
export)
  docker exec interlat python $S/export_rollout.py --run_dir data/alfworld/collect/blind \
    --out data/alfworld/rollout/blind --blind /work/ISAC/results/alfworld-4b-gate/blind_games.csv ;;
check)
  docker exec -e CUDA_VISIBLE_DEVICES= interlat python $S/check_rollout_prompt.py --ckpt $LAT \
    --sets blind0 blind1 blind2 --run_dir data/alfworld/collect/blind --dataset_path data/alfworld/rollout/blind \
    --variants none text --train_games 0 ;;
smoke)
  docker exec interlat mkdir -p $LOGS
  for pair in "$LAT latent" "$TXT text"; do
    set -- $pair
    stamp "smoke: $2 on 5 games of blind0"
    docker exec -e PART=0/53 -e OUT=results_alfworld/_smoke interlat bash -c \
      "bash $S/rollout.sh $1 blind0 $2 > $LOGS/smoke_$2.log 2>&1" || { tail -20 "interlat/$LOGS/smoke_$2.log"; exit 1; }
    tail -2 "interlat/$LOGS/smoke_$2.log"
  done ;;
play)
  # One chunk after the other, its two channels side by side. More processes at once do not play faster on the
  # Spark (one process alone: 2.3 s per actor step; five together: 2.2 s per step between them), and each
  # holds the model (9 GiB) plus its chunk's messages.
  docker exec interlat mkdir -p $LOGS
  docker exec -d interlat bash -c "for c in 0 1 2; do
      bash $S/rollout.sh $LAT blind\$c latent > $LOGS/latent-${STEP}_blind\$c.log 2>&1 &
      bash $S/rollout.sh $TXT blind\$c text > $LOGS/text-${STEP}_blind\$c.log 2>&1 &
      wait
    done"
  stamp "started: chunks 0, 1, 2 in turn, latent and text side by side" ;;
status)
  for run in alfworld-4b-nogoal-latent-s1-$STEP alfworld-4b-nogoal-text-s1-$STEP; do
    docker exec interlat python $S/rollout_summary.py results_alfworld/$run | grep -E "^blind|!!" || true
  done
  echo "rollout processes running: $(docker exec interlat pgrep -fc 'eval_agent/main.py' || true); chunk loop running: $(docker exec interlat pgrep -fc 'for c in 0 1 2' || true)" ;;
wait)
  while docker exec interlat pgrep -f 'eval_agent/main.py|for c in 0 1 2' > /dev/null; do sleep 120; done
  stamp "no rollout process left"
  bash "$0" status ;;
*) echo "unknown stage $1"; exit 1 ;;
esac
