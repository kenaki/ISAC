#!/usr/bin/env bash
# Play ALFWorld games with a trained Qwen3-4B actor and count the games it wins.
# Runs inside the container, from interlat/ (the container's default folder):
#
#   docker exec -i interlat bash /work/ISAC/scripts/alfworld/rollout.sh <checkpoint> <seen|unseen|blind0|blind1|blind2> <arm>
#   docker exec -i interlat python /work/ISAC/scripts/alfworld/rollout_summary.py results_alfworld/<run>-<step>
#
# blind0..2 are the three chunks of the 790 games nobody trained on or played (blind_games.py); their
# messages are in data/alfworld/rollout/blind/<chunk> (export_rollout.py --blind).
#
# Arms (what sits in the actor's message slot):
#   latent  the sender's vectors for this game           (latent actor)
#   wrong   the vectors of a game with another goal      (latent actor, content control)
#   text    the sender's plan as words                   (text actor)
#   none    nothing, <bop><eop>                          (either actor)
#
# Settings, as VAR=value in front of the command (inside the container: docker exec -e VAR=value ...):
#   GOAL=hidden|visible   default: hidden when the run's name has "-nogoal-", else visible. hidden removes the
#                         task line from the actor's first turn, as data_nogoal.json does in training. Asking
#                         for the setup the actor was not trained in writes to <run>-<step>-goal<GOAL>/
#   AGENT=hidden_greedy   decoding: hidden_greedy (default), hidden_t03 (T 0.3), hidden (T 0.7)
#   SEED=0                seeds each game from its game file: the wrong arm's partner and any sampling
#   PARTS=1               N processes side by side, each with its own copy of the model (8.5 GiB) and its own
#                         slice of the games
#   PART=i/n              only slice i of n (smoke runs: PART=0/27 is 5 games)
#   OUT=results_alfworld  results root; a rerun continues where the folder stops, delete it to start over
#   MSG=data/alfworld/rollout/full   the test games' messages (scripts/alfworld/export_rollout.py);
#                         for a blind chunk the default is data/alfworld/rollout/blind/<chunk>
#   EXP=alfworld_train_inst  the play settings in rollout_cfg/ (alfworld_train_inst_1step stops after the
#                         first reply; readback_run.sh uses it)
# A set named blind<anything> plays every game below json_2.1.1/isac_blind/<set> (readback_run.sh makes such
# folders for the games its verifier flags); give MSG with it.
set -euo pipefail
CKPT=${1:?checkpoint folder, e.g. runs/alfworld-4b-nogoal-latent-s1/checkpoint-250}
SET=${2:?seen, unseen or blind0..2}
ARM=${3:?latent, wrong, text or none}
shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/../../interlat"

case $SET in seen) SPLIT=dev; N=140 ;; unseen) SPLIT=test; N=134 ;;
  blind*) SPLIT=$SET; MSG=${MSG:-data/alfworld/rollout/blind/$SET}
    N=$(find "${ALFWORLD_CACHE_PATH:?}/json_2.1.1/isac_blind/$SET" -name game.tw-pddl | wc -l) ;;
  *) echo "set must be seen, unseen or blind0..2"; exit 1 ;; esac
case $ARM in latent) VAR=none ;; wrong) VAR=cross_task ;; text) VAR=text ;; none) VAR=no_comm ;;
  *) echo "arm must be latent, wrong, text or none"; exit 1 ;; esac
[[ -f $CKPT/hidden_mha_state.pt && -f $CKPT/model.safetensors.index.json ]] || { echo "$CKPT has no weights"; exit 1; }
RUN=$(basename "$(dirname "$CKPT")"); STEP=${CKPT##*checkpoint-}
TRAINED=$([[ $RUN == *-nogoal-* ]] && echo hidden || echo visible)   # the setup the actor was trained in
GOAL=${GOAL:-$TRAINED}
case $GOAL in hidden) HIDE=--hide_goal ;; visible) HIDE= ;; *) echo "GOAL must be hidden or visible"; exit 1 ;; esac
AGENT=${AGENT:-hidden_greedy}; SEED=${SEED:-0}; PARTS=${PARTS:-1}
TAG=$RUN-$STEP; [[ $GOAL == "$TRAINED" ]] || TAG=$TAG-goal$GOAL   # an actor played in the other setup gets its own folder
DEST=${OUT:-results_alfworld}/$TAG/$SET/$ARM
[[ $AGENT == hidden_greedy ]] || DEST=$DEST-$AGENT-s$SEED
echo "[rollout] $RUN step $STEP | $SET ($N games) | arm $ARM | goal $GOAL | $AGENT seed $SEED -> $DEST"

run() {  # run <output folder> [part args]
  local out=$1; shift
  mkdir -p "$out"
  python -u eval/alfworld/eval_agent/main.py --loop '' --model_path "$CKPT" \
    --dataset_path "${MSG:-data/alfworld/rollout/full}" --split $SPLIT --variants $VAR $HIDE --wrong_other_goal \
    --exp_path "$HERE/rollout_cfg" --exp_config "${EXP:-alfworld_train_inst}" \
    --agent_config "$AGENT" --seed "$SEED" --output_path "$out" --trace --enable_timing "$@"
}

if [[ -n ${PART:-} ]]; then
  run "$DEST/part${PART%/*}-${PART#*/}" --part_num "${PART#*/}" --part_idx "${PART%/*}" "$@"
elif (( PARTS > 1 )); then
  pids=()
  for ((i = 0; i < PARTS; i++)); do
    mkdir -p "$DEST/part$i-$PARTS"
    run "$DEST/part$i-$PARTS" --part_num "$PARTS" --part_idx "$i" "$@" > "$DEST/part$i-$PARTS/stdout.log" 2>&1 &
    pids+=($!)
  done
  fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  (( fail == 0 )) || { echo "[rollout] a part failed: see $DEST/part*/stdout.log"; exit 1; }
else
  run "$DEST" "$@"
fi
python "$HERE/rollout_summary.py" "$DEST"
