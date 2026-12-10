#!/usr/bin/env bash
# Repair-and-retry test on the games the frozen readback verifier flagged with plan 1, end to end on the Spark
# host. Run from the ISAC root. Rules: docs/switch-gate-notes.md, first section; scoring: repair_test.py.
#
#   bash scripts/alfworld/repair_run.sh pick      draw and freeze the 98 control games, link their folders
#   bash scripts/alfworld/repair_run.sh export    plan-2 messages of the 1,064 games (CPU, 5 min, 5.5 GB)
#   bash scripts/alfworld/repair_run.sh smoke     one-step plays of a few games per arm into results_alfworld/_smoke/repair
#   bash scripts/alfworld/repair_run.sh play      detached: the four new arms, one lane each, 20 steps (GPU)
#   bash scripts/alfworld/repair_run.sh status    how far each arm is, and whether anything runs
#   bash scripts/alfworld/repair_run.sh wait      returns when no process of this test is left
#   bash scripts/alfworld/repair_run.sh score     the two pre-set tests -> results/alfworld-4b-gate/repair_test.json
#
# All plays: the latent actor, checkpoint 500, greedy, seed 0, as every greedy play before. Arms:
#   shown    flagged games, plan 1, the goal line left in the prompt (GOAL=visible)
#   retry    flagged games, plan 2, goal hidden
#   c_hidden, c_shown   control games, plan 1, goal hidden and goal shown
# The flagged games with plan 1 and the goal hidden were played by readback_run.sh. Every stage skips finished work.
set -euo pipefail
cd "$(dirname "$0")/../.."
S=/work/ISAC/scripts/alfworld
LAT=runs/alfworld-4b-nogoal-latent-s1/checkpoint-500
P1=data/alfworld/rollout/p1
P2=data/alfworld/rollout/p2
ROOT=results_alfworld/repair
LOGS=logs/alfworld/rollout/repair
GAMES=/work/ISAC/external/alfworld_data/json_2.1.1
SETS="seen unseen blind0 blind1 blind2"
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }
msg() { case $2 in seen) echo $1/full_seen ;; unseen) echo $1/full ;; *) echo $1/blind/$2 ;; esac; }   # msg <plan folder> <set>

# lane <name> <game folder prefix> <plan folder> <results folder> <goal>: one arm, its sets in turn
lane() {
  local c=""
  for s in $SETS; do
    docker exec interlat test -d $GAMES/isac_blind/$2$s || continue
    c+="GOAL=$5 OUT=$ROOT/$4 MSG=$(msg $3 $s) bash $S/rollout.sh $LAT $2$s latent > $LOGS/$1_$s.log 2>&1; "
  done
  echo "$c"
}

case ${1:?stage} in
pick)
  docker exec interlat python $S/repair_test.py pick ;;
export)
  docker exec interlat bash -c "set -e
    [[ -f $P2/full/meta.json ]] || python $S/export_rollout.py --run_dir data/alfworld/collect/full --out $P2/full --plan 2
    [[ -f $P2/blind/meta.json ]] || python $S/export_rollout.py --run_dir data/alfworld/collect/blind --out $P2/blind --plan 2 \
        --blind /work/ISAC/results/alfworld-4b-gate/blind_games.csv
    # a set named blind* reads validation.parquet: the seen games' messages under that name
    mkdir -p $P2/full_seen && [[ -f $P2/full_seen/validation.parquet ]] || ln $P2/full/test.parquet $P2/full_seen/validation.parquet
    du -sh $P2/*" ;;
smoke)
  # mechanics only: one step, 2 or 3 games per arm
  docker exec interlat mkdir -p $LOGS
  one() { docker exec -e PART=0/6 -e EXP=alfworld_train_inst_1step -e OUT=results_alfworld/_smoke/repair/$3 -e GOAL=$4 \
            -e MSG=$(msg $2 unseen) interlat bash -c "bash $S/rollout.sh $LAT $1unseen latent > $LOGS/smoke_$5.log 2>&1" \
            || { tail -20 "interlat/$LOGS/smoke_$5.log"; exit 1; }
          tail -2 "interlat/$LOGS/smoke_$5.log"; }
  one blindrb_ $P1 p1 visible shown
  one blindrb_ $P2 p2 hidden retry
  one blindrc_ $P1 p1 hidden c_hidden
  one blindrc_ $P1 p1 visible c_shown ;;
play)
  docker exec interlat mkdir -p $LOGS
  a=$(lane shown blindrb_ $P1 p1 visible); b=$(lane retry blindrb_ $P2 p2 hidden)
  c=$(lane c_hidden blindrc_ $P1 p1 hidden); d=$(lane c_shown blindrc_ $P1 p1 visible)
  [[ -n $a && -n $c ]] || { echo "game folders are missing: run the pick stage (and readback_run.sh flag) first"; exit 1; }
  docker exec interlat test -f $P2/full_seen/validation.parquet || { echo "plan-2 messages are missing: run the export stage"; exit 1; }
  docker exec -d interlat bash -c "( $a ) & ( $b ) & ( $c ) & ( $d ) & wait"
  stamp "started: four arms side by side (goal shown and plan-2 retry on the flagged games; goal hidden and shown on the control games)" ;;
status)
  for d in p1/alfworld-4b-nogoal-latent-s1-500-goalvisible/blindrb_ p2/alfworld-4b-nogoal-latent-s1-500/blindrb_ \
           p1/alfworld-4b-nogoal-latent-s1-500/blindrc_ p1/alfworld-4b-nogoal-latent-s1-500-goalvisible/blindrc_; do
    n=$(docker exec interlat bash -c "find $ROOT/${d}* -name '[0-9]*.json' 2>/dev/null | wc -l")
    echo "$d*: $n games written"
  done
  echo "processes of this test running: $(docker exec interlat pgrep -fc 'results_alfworld/repair' || true)" ;;
wait)
  while docker exec interlat pgrep -f 'results_alfworld/repair' > /dev/null; do sleep 60; done
  stamp "no process of this test is left"
  bash "$0" status ;;
score)
  shift
  docker exec -e HF_HUB_OFFLINE=1 interlat python $S/repair_test.py score "$@" ;;
*) echo "unknown stage $1"; exit 1 ;;
esac
