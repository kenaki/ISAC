#!/usr/bin/env bash
# ALFWorld actors (Qwen3-4B) on a rented pod: the BIRD pod scripts with the ALFWorld settings.
# Runbook: scripts/alfworld/POD.md.
#
#   bash scripts/alfworld/pod.sh setup                      environment, base model, message cache
#   GOAL=visible bash scripts/alfworld/pod.sh check         the longest games first (does the worst batch fit),
#                                                           then 10 real steps of each actor: speed, cost, RAM
#   GOAL=visible bash scripts/alfworld/pod.sh all           latent actor, then text actor
#   GOAL=visible bash scripts/alfworld/pod.sh train latent  one actor (latent|text) [seed]
#   GOAL=visible bash scripts/alfworld/pod.sh fetch <ip> <port> <pod_id>     on the Spark: pull finished runs
#
# GOAL has no default, so the setup is always chosen on purpose:
#   visible  the paper's setup: the actor's first turn has the task line. Runs alfworld-4b-<arm>-s<seed>
#   hidden   the task line is removed from the actor's first turn; the message is its only source of the
#            goal. Runs alfworld-4b-nogoal-<arm>-s<seed>
# Everything the BIRD scripts read passes through: STEPS, PRICE, STOP_POD, KEEP_ALL, MEMFRAC, ...
# BS (games per card) is 2 here; give the same BS to `check` and to `all` if you change it.
set -euo pipefail
CMD=${1:?setup, check, train, all or fetch}; shift
S=$(cd "$(dirname "$0")/../bird" && pwd)
export BENCH=alfworld
export PREP=${PREP:-1024}          # message slot; the longest plan is 949 tokens
export MAXLEN=${MAXLEN:-2880}      # every game is padded to this (our earlier ALFWorld runs' value); 11 of the
                                   # 3,119 games are longer and lose their last turns
export SAVE_STEPS=${SAVE_STEPS:-250}
# 2 games per card on any number of cards: the released code's own per-card batch (its train.py forces 2). The
# paper states only "a global batch size of 16", not the cards or any accumulation. On 8 cards 2 per card is the
# 16 in one pass; on 4 cards it is 2 accumulation steps. At 4 games per card the latent actor's longest batches
# do not fit an 80 GB card (POD.md step 4: about 83 GiB estimated). BS=4 in front of the command asks for it anyway.
export BS=${BS:-2}
# Cut each batch to its longest game instead of padding every game to MAXLEN (the median game is 1,047
# tokens). Same losses to 4 digits on the Spark test, 43% less time. TRIM=0 turns it off.
export TRIM=${TRIM-1}
# The validation loss does not decide which ALFWorld checkpoint plays best (rollouts do), so besides the
# lowest-loss checkpoint these are kept too. About 9 GB each.
export KEEP_STEPS=${KEEP_STEPS-"1000 2000 3000"}
# Skip the print of every parameter's statistics every 50 steps: about a minute each with Qwen3-4B, an hour
# per actor over 3,000 steps (measured on the BIRD pod run). It only prints. NO_DUMP= brings it back.
export NO_DUMP=${NO_DUMP-1}
if [ "$CMD" != setup ]; then
  case ${GOAL:-} in
    visible) export NAME=alfworld-4b DATA_JSON=data.json ;;
    hidden)  export NAME=alfworld-4b-nogoal DATA_JSON=data_nogoal.json ;;
    *) echo "set GOAL=visible (the paper's setup) or GOAL=hidden (task line removed from the actor's turn)"; exit 1 ;;
  esac
fi
case $CMD in
  setup) exec bash "$S/pod_setup.sh" "$@" ;;
  check) exec bash "$S/pod_check.sh" "$@" ;;
  train) exec bash "$S/pod_train.sh" "$@" ;;
  all)   exec bash "$S/pod_all.sh" "$@" ;;
  fetch) exec bash "$S/pod_fetch.sh" "$@" ;;
  *) echo "unknown command $CMD"; exit 1 ;;
esac
