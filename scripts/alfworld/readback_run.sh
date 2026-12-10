#!/usr/bin/env bash
# Test of the frozen readback verifier on fresh messages (plan 1 of the 1,064 games), end to end on the Spark
# host. Run from the ISAC root. The verifier is fitted once (readback_verifier.py fit) and never refitted.
#
#   bash scripts/alfworld/readback_run.sh export     plan-1 messages of the 1,064 games (CPU, 5 min, 5.5 GB)
#   bash scripts/alfworld/readback_run.sh smoke      one-step play of 5 seen games into results_alfworld/_smoke
#   bash scripts/alfworld/readback_run.sh thoughts   detached: the latent actor's first reply on every game (GPU)
#   bash scripts/alfworld/readback_run.sh flag       score the first thoughts, freeze the flags, link the flagged games
#   bash scripts/alfworld/readback_run.sh play       detached: both channels on the flagged games, 20 steps (GPU)
#   bash scripts/alfworld/readback_run.sh status     how far thoughts and plays are, and whether anything runs
#   bash scripts/alfworld/readback_run.sh wait       returns when no process of this test is left
#   bash scripts/alfworld/readback_run.sh score      the pre-set sign test -> results/alfworld-4b-gate/readback_p1.json
#
# Settings: checkpoint 500 of both hidden-goal actors, greedy, seed 0, as every greedy play before; the only
# change is the message, plan 1 in place of plan 0. Every stage skips finished work.
set -euo pipefail
cd "$(dirname "$0")/../.."
S=/work/ISAC/scripts/alfworld
LAT=runs/alfworld-4b-nogoal-latent-s1/checkpoint-500
TXT=runs/alfworld-4b-nogoal-text-s1/checkpoint-500
P1=data/alfworld/rollout/p1
ROOT=results_alfworld/readback_p1
LOGS=logs/alfworld/rollout/readback_p1
GAMES=/work/ISAC/external/alfworld_data/json_2.1.1
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }
msg() { case $1 in seen) echo $P1/full ;; unseen) echo $P1/full ;; *) echo $P1/blind/$1 ;; esac; }       # one-step plays
msg_flagged() { case $1 in seen) echo $P1/full_seen ;; unseen) echo $P1/full ;; *) echo $P1/blind/$1 ;; esac; }

case ${1:?stage} in
export)
  docker exec interlat bash -c "set -e
    [[ -f $P1/full/meta.json ]] || python $S/export_rollout.py --run_dir data/alfworld/collect/full --out $P1/full --plan 1
    [[ -f $P1/blind/meta.json ]] || python $S/export_rollout.py --run_dir data/alfworld/collect/blind --out $P1/blind --plan 1 \
        --blind /work/ISAC/results/alfworld-4b-gate/blind_games.csv
    # a set named blind* reads validation.parquet: the seen games' messages under that name
    mkdir -p $P1/full_seen && [[ -f $P1/full_seen/validation.parquet ]] || ln $P1/full/test.parquet $P1/full_seen/validation.parquet
    du -sh $P1/*" ;;
smoke)
  docker exec interlat mkdir -p $LOGS
  docker exec -e PART=0/27 -e EXP=alfworld_train_inst_1step -e OUT=results_alfworld/_smoke/readback_p1 -e MSG=$P1/full interlat \
    bash -c "bash $S/rollout.sh $LAT seen latent > $LOGS/smoke.log 2>&1" || { tail -20 "interlat/$LOGS/smoke.log"; exit 1; }
  tail -3 "interlat/$LOGS/smoke.log" ;;
thoughts)
  # two lanes side by side; a lane plays its sets in turn
  docker exec interlat mkdir -p $LOGS
  one() { echo "EXP=alfworld_train_inst_1step OUT=$ROOT/thoughts MSG=$(msg "$1") bash $S/rollout.sh $LAT $1 latent > $LOGS/thoughts_$1.log 2>&1"; }
  docker exec -d interlat bash -c "( $(one seen); $(one unseen); $(one blind0) ) & ( $(one blind1); $(one blind2) ) & wait"
  stamp "started: one-step latent plays of the 1,064 games, plan 1" ;;
flag)
  docker exec -e HF_HUB_OFFLINE=1 interlat python $S/readback_test.py flag ;;
play)
  docker exec interlat mkdir -p $LOGS
  cmd=""
  for s in seen unseen blind0 blind1 blind2; do
    docker exec interlat test -d $GAMES/isac_blind/blindrb_$s || continue
    m=$(msg_flagged $s)
    cmd+="OUT=$ROOT/plays MSG=$m bash $S/rollout.sh $LAT blindrb_$s latent > $LOGS/play_latent_$s.log 2>&1 &
          OUT=$ROOT/plays MSG=$m bash $S/rollout.sh $TXT blindrb_$s text > $LOGS/play_text_$s.log 2>&1 &
          wait; "
  done
  [[ -n $cmd ]] || { echo "no flagged games are linked: run the flag stage first"; exit 1; }
  docker exec -d interlat bash -c "$cmd"
  stamp "started: both channels on the flagged games, one set after the other" ;;
status)
  for d in thoughts/alfworld-4b-nogoal-latent-s1-500 plays/alfworld-4b-nogoal-latent-s1-500 plays/alfworld-4b-nogoal-text-s1-500; do
    n=$(docker exec interlat bash -c "find $ROOT/$d -name '[0-9]*.json' 2>/dev/null | wc -l")
    echo "$d: $n games written"
  done
  echo "processes of this test running: $(docker exec interlat pgrep -fc 'readback_p1' || true)" ;;
wait)
  while docker exec interlat pgrep -f 'readback_p1' > /dev/null; do sleep 60; done
  stamp "no process of this test is left"
  bash "$0" status ;;
score)
  docker exec interlat python $S/readback_test.py score ;;
*) echo "unknown stage $1"; exit 1 ;;
esac
