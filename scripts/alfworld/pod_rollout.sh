#!/usr/bin/env bash
# ALFWorld rollouts of the Qwen3-4B actors on a rented pod (several cards, one run per card).
# A run = one checkpoint, one set of games, one arm; scripts/alfworld/rollout.sh plays it.
#
# On the Spark, from ~/ISAC:
#   STEP=<250|500|1000> bash scripts/alfworld/pod_rollout.sh upload <ip> <port>
#   bash scripts/alfworld/pod_rollout.sh fetch <ip> <port> [pod_id]     # while the pod runs; STOP=1 stops the pod at the end
# On the pod, from /workspace/ISAC:
#   bash scripts/alfworld/pod_rollout.sh setup      # Python environment, versions, GPUs, message cache
#   setsid nohup bash scripts/alfworld/pod_rollout.sh run > /workspace/rollout.log 2>&1 &
#   bash scripts/alfworld/pod_rollout.sh status     # games done, games won so far, seconds per game
#
# Settings (VAR=value in front of the command):
#   STEP    upload: the checkpoint step of both actors (no default: it is chosen on purpose)
#   CKPTS   instead of STEP: the checkpoint folders, relative to interlat/, space separated.
#           run: default = every checkpoint that was uploaded
#   SETS    run: "unseen" (default), "seen", or "seen unseen"
#   PER_GPU run: rollout processes per card (default 1; a process holds 9 GiB)
#   AGENT, SEED, GOAL   passed to rollout.sh (default greedy, seed 0, the goal setting the actor was trained in)
# Arms follow the actor: latent, wrong, none for a *-latent-* run; text, none for a *-text-* run.
# `run` also replays the prompt check's fingerprints (rollout_cfg/first_inputs_ref.json, written on the Spark
# by check_rollout_prompt.py --dump_ref) on the pod's CPUs while the cards play: the pod's environment,
# tokenizer and message loader must give the actor the same first input, game by game, as the Spark's.
# A rerun of `run` continues: finished games are skipped.
set -euo pipefail
CMD=${1:?upload, setup, run, status or fetch}; shift
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
LOGS=interlat/logs/alfworld/rollout
REMOTE=${REMOTE:-/workspace/ISAC}   # the repo's place on the pod (upload and fetch)
STAGES=$LOGS/pod_stages.log
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }
arms_of() { case $1 in *-latent-*) echo "latent wrong none" ;; *-text-*) echo "text none" ;; *) echo "none" ;; esac; }

pod_env() {
  export ALFWORLD_DATA=$ROOT/external/alfworld_data ALFWORLD_CACHE_PATH=$ROOT/external/alfworld_data
  export HF_HOME=${HF_HOME:-/workspace/hf} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
  # shellcheck disable=SC1091
  [[ ${VENV:-} == none ]] || source "${VENV:-/workspace/venv}/bin/activate"   # VENV=none: tests in the Spark container
}

case $CMD in
upload)
  IP=${1:?pod ip}; PORT=${2:?ssh port}
  SSH="ssh -p $PORT -i ${KEY:-$HOME/.ssh/id_ed25519} -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes"
  cd "$ROOT"
  if [[ -z ${CKPTS:-} ]]; then
    : "${STEP:?set STEP=250, 500 or 1000 (or CKPTS=\"runs/<run>/checkpoint-N ...\")}"
    CKPTS="runs/alfworld-4b-nogoal-latent-s1/checkpoint-$STEP runs/alfworld-4b-nogoal-text-s1/checkpoint-$STEP"
  fi
  [[ -f scripts/alfworld/rollout_cfg/first_inputs_ref.json ]] || { echo "no rollout_cfg/first_inputs_ref.json: run check_rollout_prompt.py --dump_ref first"; exit 1; }
  paths=()
  for c in $CKPTS; do
    [[ -f interlat/$c/hidden_mha_state.pt && -f interlat/$c/model.safetensors.index.json ]] || { echo "interlat/$c has no weights"; exit 1; }
    paths+=("interlat/$c")
  done
  stamp "uploading code, games, messages and ${#paths[@]} checkpoints ($(du -shc "${paths[@]}" | tail -1 | cut -f1))"
  big=$(for p in "${paths[@]}"; do ls "$p"/model-*.safetensors "$p"/hidden_mha_state.pt; done; ls interlat/data/alfworld/rollout/full/*.parquet)
  # The weights and the messages go first, as chunks over many connections at once: on 2026-12-02 one connection
  # from the Spark to a pod carried 0.1 MB/s and about 100 carried 10 to 23. PUSH=rsync sends them with the rest.
  if [[ -z ${DRY:-} && ${PUSH:-parallel} == parallel ]]; then
    P=${P:-128} bash "$HERE/pod_push_parallel.sh" "$IP" "$PORT" $big 2>&1 | grep -v "Connection closed\|Connection reset\|kex_exchange"
  fi
  DEST="root@$IP:$REMOTE/"; N=
  if [[ -n ${DRY:-} ]]; then DEST=$(mktemp -d)/; N="-n --stats"; fi   # DRY=1: only list what would be sent
  rsync -aR --partial --info=progress2 $N --exclude __pycache__ --exclude training_args.bin -e "$SSH" \
    scripts/alfworld scripts/bird/common.py interlat/eval/alfworld/eval_agent interlat/core_training \
    interlat/data/alfworld/rollout/full \
    external/alfworld_data/base_config.yaml external/alfworld_data/logic \
    external/alfworld_data/json_2.1.1/valid_seen external/alfworld_data/json_2.1.1/valid_unseen \
    "${paths[@]}" "$DEST"
  [[ -z ${DRY:-} ]] || exit 0
  stamp "comparing checksums of the weights and the messages"
  here=$(sha256sum $big)
  there=$($SSH "root@$IP" "cd $REMOTE && sha256sum $(echo $big)")
  if [[ "$here" == "$there" ]]; then stamp "upload verified: $(echo "$big" | wc -l) files match"
  else stamp "CHECKSUMS DIFFER: run the upload again"; diff <(echo "$here") <(echo "$there") || true; exit 1; fi
  echo "next, on the pod: cd $REMOTE && bash scripts/alfworld/pod_rollout.sh setup"
  ;;

setup)
  cd "$ROOT"
  VENV=${VENV:-/workspace/venv}
  [[ -x $VENV/bin/python ]] || python -m venv "$VENV" --system-site-packages   # keeps the template's torch + CUDA build
  pod_env
  pip install -q --upgrade pip
  # the versions the Spark rollouts ran with (2026-12-02)
  pip install -q "transformers==4.57.6" "datasets==5.0.1" "accelerate==1.15.0" "alfworld==0.4.2" "textworld==1.7.0" \
    safetensors pandas pyarrow colorama psutil pyyaml tqdm
  mkdir -p "$LOGS"
  python - <<'PY'
import os, shutil, torch, transformers, datasets, pandas, pyarrow, alfworld, textworld
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| transformers", transformers.__version__, "| datasets",
      datasets.__version__, "| pandas", pandas.__version__, "| pyarrow", pyarrow.__version__, "| textworld", textworld.__version__)
n = torch.cuda.device_count()
print("GPUs:", n, [f"{torch.cuda.get_device_properties(i).name} {torch.cuda.get_device_properties(i).total_memory / 2**30:.0f} GiB" for i in range(n)])
ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
    try:
        v = open(p).read().strip()
        if v != "max" and int(v) / 2**30 < ram:
            ram = int(v) / 2**30
    except (OSError, ValueError):
        pass
print(f"RAM: {ram:.0f} GiB (about 12 GiB per rollout process) | free on /workspace: {shutil.disk_usage('/workspace').free / 2**30:.0f} GiB")
assert n > 0, "no GPU visible"
# A rollout step is mostly Python between the model's tokens, so a slow CPU makes the cards wait. On 2026-12-02 a
# pod's cores ran at 400 MHz under load (this loop took 4.2 s) and a game took 130 s instead of 25.
import time
t = time.time(); x = 0
for i in range(5_000_000):
    x += i * i
dt = time.time() - t
print(f"CPU: this loop took {dt:.2f} s (about 0.3 s on a healthy machine)" + ("  <-- SLOW MACHINE: rent another pod" if dt > 1.0 else ""))
PY
  # build the message cache once, so the rollout processes do not all build it at launch; and load the games
  (cd interlat && python - <<'PY'
import datasets, sys
for split in (datasets.Split.TEST, datasets.Split.VALIDATION):
    d = datasets.load_dataset("data/alfworld/rollout/full", split=split)
    print("messages:", split, len(d), "games")
sys.path.insert(0, "eval/alfworld/eval_agent")
import tasks
for split, n in (("dev", 140), ("test", 134)):
    gen, k = tasks.AlfWorldTask.load_tasks(split, 27, 0)
    first = next(iter(gen))
    assert k and "Your task is to:" in first.observation, first.observation
    print("games:", split, "ok:", first.game_file.split("json_2.1.1/")[-1])
PY
  ) 2>&1 | grep -E "^(messages|games):|Error|error|Traceback" || { echo "SETUP FAILED: the messages or the games did not load"; exit 1; }
  ls -d interlat/runs/*/checkpoint-* | sed 's/^/checkpoint: /'
  echo "setup done; next: setsid nohup bash scripts/alfworld/pod_rollout.sh run > /workspace/rollout.log 2>&1 &"
  ;;

run)
  cd "$ROOT"; pod_env
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  mkdir -p "$LOGS"
  CKPTS=${CKPTS:-$(cd interlat && ls -d runs/alfworld-4b*/checkpoint-* | tr '\n' ' ')}
  SETS=${SETS:-unseen}; PER_GPU=${PER_GPU:-1}
  NGPU=$(nvidia-smi -L | wc -l)
  jobs=()
  for c in $CKPTS; do for s in $SETS; do for a in $(arms_of "$c"); do jobs+=("$c $s $a"); done; done; done
  slots=$((NGPU * PER_GPU))
  [[ ! -f $STAGES ]] || mv "$STAGES" "$STAGES.$(date -u +%H%M%S)"   # an earlier launch's lines
  stamp "run: ${#jobs[@]} runs on $NGPU cards, $PER_GPU per card ($slots at once)" | tee -a "$STAGES"
  # the fingerprint replay, on the CPUs, while the cards play (one reference file per goal setting)
  G=${GOAL:-$([[ ${CKPTS%% *} == *-nogoal-* ]] && echo hidden || echo visible)}
  REF=$HERE/rollout_cfg/first_inputs_ref.json; [[ $G == hidden ]] || REF=$HERE/rollout_cfg/first_inputs_ref_$G.json
  [[ -f $REF ]] || { echo "no $REF: on the Spark run check_rollout_prompt.py --goal $G --dump_ref first"; exit 1; }
  stamp "goal $G for every run${GOAL:+ (set by GOAL)}" >> "$STAGES"
  ( cd interlat && CUDA_VISIBLE_DEVICES= python "$HERE/check_rollout_prompt.py" --ckpt "${CKPTS%% *}" \
      --goal "$G" --verify_ref "$REF" > "$ROOT/$LOGS/pod_verify.log" 2>&1 \
      && stamp "verify PASSED: $(tail -1 "$ROOT/$LOGS/pod_verify.log")" >> "$ROOT/$STAGES" \
      || stamp "VERIFY FAILED: the pod's rollout inputs differ from the Spark's, do not use these results ($LOGS/pod_verify.log)" >> "$ROOT/$STAGES" ) &
  for ((s = 0; s < slots; s++)); do
    (
      for ((i = s; i < ${#jobs[@]}; i += slots)); do
        read -r c set arm <<< "${jobs[$i]}"
        name=$(basename "$(dirname "$c")")-${c##*checkpoint-}_${set}_$arm${GOAL:+_goal$GOAL}
        stamp "start $name on card $((s % NGPU))" >> "$STAGES"
        if CUDA_VISIBLE_DEVICES=$((s % NGPU)) bash "$HERE/rollout.sh" "$c" "$set" "$arm" > "$LOGS/pod_$name.log" 2>&1; then
          stamp "done $name: $(tail -1 "$LOGS/pod_$name.log")" >> "$STAGES"
        else
          stamp "FAILED $name (see $LOGS/pod_$name.log)" >> "$STAGES"
        fi
      done
    ) &
  done
  wait
  if grep -q "FAILED" "$STAGES"; then stamp "ENDED WITH FAILURES" | tee -a "$STAGES"; exit 1; fi
  stamp "ALL DONE" | tee -a "$STAGES"
  ;;

status)
  cd "$ROOT"; pod_env
  tail -n 12 "$STAGES" 2>/dev/null || echo "no run started"
  for d in interlat/results_alfworld/[!_]*/; do [[ -d $d ]] && python "$HERE/rollout_summary.py" "${d%/}"; done
  ;;

fetch)
  IP=${1:?pod ip}; PORT=${2:?ssh port}; POD=${3:-}
  SSH="ssh -p $PORT -i ${KEY:-$HOME/.ssh/id_ed25519} -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes"
  R=root@$IP
  cd "$ROOT"
  # the results folder on the Spark was made by the container (root): make it this user's, so rsync can write
  docker exec interlat bash -c "mkdir -p /work/ISAC/interlat/results_alfworld && chown -R $(id -u):$(id -g) /work/ISAC/interlat/results_alfworld"
  mkdir -p "$LOGS/pod"
  pull() {
    rsync -a --partial --exclude '/_*' -e "$SSH" "$R:$REMOTE/interlat/results_alfworld/" interlat/results_alfworld/ &&
    rsync -a -e "$SSH" "$R:$REMOTE/$LOGS/" "$LOGS/pod/"
  }
  miss=0
  while true; do
    stages=$($SSH "$R" "cat $REMOTE/$STAGES 2>/dev/null") || {
      miss=$((miss + 1)); [[ $miss -ge ${GIVE_UP:-20} ]] && { stamp "pod not reachable $miss times in a row: giving up. What arrived is in interlat/results_alfworld"; exit 2; }
      stamp "pod not reachable, retrying"; sleep 60; continue; }
    miss=0
    pull || { stamp "rsync failed, will retry"; sleep 60; continue; }
    stamp "$(echo "$stages" | grep -c ' done ') runs done, $(find interlat/results_alfworld -name '[0-9]*.json' -not -path '*/_smoke/*' | wc -l) games here"
    if echo "$stages" | grep -q "FAILED"; then
      stamp "a run or the verify step FAILED on the pod; not stopping it:"; echo "$stages" | grep FAILED; exit 1
    fi
    if echo "$stages" | grep -q "ALL DONE"; then
      left=$(rsync -an --stats --exclude '/_*' -e "$SSH" "$R:$REMOTE/interlat/results_alfworld/" interlat/results_alfworld/ | awk -F': ' '/Number of regular files transferred/{print $2}') || true
      [[ ${left:-1} == 0 ]] || { stamp "not verified yet (files left: ${left:-?}), will retry"; sleep 30; continue; }
      echo "$stages" | grep -q "verify PASSED" || { stamp "ALL DONE but no 'verify PASSED' line on the pod: not stopping it"; exit 1; }
      stamp "everything is on the Spark: interlat/results_alfworld, logs in $LOGS/pod"
      for d in interlat/results_alfworld/[!_]*/; do docker exec -i interlat python /work/ISAC/scripts/alfworld/rollout_summary.py "${d#interlat/}"; done
      if [[ -n ${STOP:-} && -n $POD ]]; then
        stamp "stopping pod $POD"
        $SSH "$R" "source /etc/rp_environment 2>/dev/null; runpodctl stop pod $POD" && stamp "stop requested" || stamp "COULD NOT STOP THE POD: stop it in the RunPod console"
      else
        stamp "the pod is still running: stop it in the RunPod console (STOP=1 with the pod id does it here)"
      fi
      exit 0
    fi
    sleep 60
  done
  ;;

*) echo "unknown command $CMD"; exit 1 ;;
esac
