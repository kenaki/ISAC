#!/usr/bin/env bash
# review test T1 (temporary): same stand-in run with and without the parameter print
cd /work/ISAC
export BENCH=alfworld NAME=alfworld-4b-nogoal DATA_JSON=data_nogoal.json PREP=1024 MAXLEN=2880 TRIM=1
export STEPS=4 EVAL_STEPS=2 SAVE_STEPS=2 MODEL=runs/_tiny/qwen3-2560-2layer DATA=data/alfworld/train/smoke64 MEMFRAC=0.6
RUN=rev-dump-on bash scripts/bird/pod_train.sh latent
NO_DUMP=1 RUN=rev-dump-off bash scripts/bird/pod_train.sh latent
echo T1-DONE
