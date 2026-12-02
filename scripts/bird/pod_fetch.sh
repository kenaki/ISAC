#!/usr/bin/env bash
# Run on the Spark while a pod trains (from ~/ISAC). It pulls each actor's run folder, with its one
# remaining checkpoint, as soon as that actor's training has finished, then the logs, and with STOP=1
# stops the pod once everything is verified here. Needed when the pod has no network volume: its disk
# is erased when it stops.
#
#   setsid nohup bash scripts/bird/pod_fetch.sh <ip> <port> <pod_id> > interlat/logs/bird/pod_fetch.log 2>&1 &
#
# Env: STOP=1 to stop the pod at the end; KEY (~/.ssh/id_ed25519); RUNS ("<NAME>-latent-s1 <NAME>-text-s1");
#      BENCH (bird) and NAME (<BENCH>-4b) as in pod_train.sh.
# It never stops the pod if a stage failed or a download could not be verified.
set -uo pipefail
IP=${1:?pod ip}; PORT=${2:?ssh port}; POD=${3:?pod id}
KEY=${KEY:-$HOME/.ssh/id_ed25519}
BENCH=${BENCH:-bird}
NAME=${NAME:-$BENCH-4b}
RUNS=${RUNS:-"$NAME-latent-s1 $NAME-text-s1"}
SSH="ssh -p $PORT -i $KEY -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes"
R=root@$IP
REMOTE=/workspace/ISAC/interlat
cd "$(dirname "$0")/../.."          # ~/ISAC
mkdir -p interlat/logs/$BENCH/pod
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }
remote() { $SSH "$R" "$@"; }

fetched=""
miss=0
while true; do
  stages=$(remote "cat $REMOTE/logs/$BENCH/pod_all_stages.log 2>/dev/null; echo ---; tail -3 /workspace/pod_all.log 2>/dev/null") || {
    miss=$((miss + 1))
    if [ "$miss" -ge "${GIVE_UP:-20}" ]; then   # a pod that stopped itself (STOP_POD=1 there) never answers again
      stamp "pod not reachable $miss times in a row: it has probably stopped. On the Spark so far: runs${fetched:- none}. What is missing is on the pod's volume: start a cheap pod on that volume and run this command again with its ip and port."
      exit 2
    fi
    stamp "pod not reachable, retrying"; sleep 60; continue; }
  miss=0
  for run in $RUNS; do
    case " $fetched " in *" $run "*) continue ;; esac
    if echo "$stages" | grep -q "train $run finished"; then
      stamp "pulling $run"
      mkdir -p "interlat/runs/$run"
      rsync -a --partial -e "$SSH" "$R:$REMOTE/runs/$run/" "interlat/runs/$run/" || { stamp "rsync of $run failed, will retry"; continue; }
      # verify: a second pass must find nothing left to send, and the weights must be here
      left=$(rsync -an --stats -e "$SSH" "$R:$REMOTE/runs/$run/" "interlat/runs/$run/" | awk -F': ' '/Number of regular files transferred/{print $2}')
      if [ "${left:-1}" = "0" ] && ls interlat/runs/$run/checkpoint-*/model*.safetensors >/dev/null 2>&1; then
        fetched="$fetched $run"
        stamp "have $run: $(du -sh interlat/runs/$run | cut -f1), checkpoint $(ls -d interlat/runs/$run/checkpoint-* | xargs -n1 basename | tr '\n' ' ')"
      else
        stamp "$run not verified yet (files left: ${left:-?}), will retry"
      fi
    fi
  done
  # a failure counts only while it is the latest news: a stage that failed and was started again leaves its
  # FAILED line in the stage log, followed by the new launch line ("... train <run>: <arm> seed ...")
  if [ "$(echo "$stages" | awk '/FAILED/{f=1} /\] train [^ ]+: /{f=0} END{print f+0}')" = 1 ]; then
    stamp "a stage FAILED on the pod; not stopping it. Last lines:"; echo "$stages" | tail -4
    rsync -a -e "$SSH" "$R:$REMOTE/logs/$BENCH/" interlat/logs/$BENCH/pod/ ; exit 1
  fi
  all=1; for run in $RUNS; do case " $fetched " in *" $run "*) ;; *) all=0 ;; esac; done
  if [ $all = 1 ] && echo "$stages" | grep -q "ALL DONE"; then
    rsync -a -e "$SSH" "$R:$REMOTE/logs/$BENCH/" interlat/logs/$BENCH/pod/ && rsync -a -e "$SSH" "$R:/workspace/pod_all.log" "$R:/workspace/setup.log" interlat/logs/$BENCH/pod/
    stamp "everything is on the Spark: runs$fetched; logs in interlat/logs/$BENCH/pod/"
    if [ -n "${STOP:-}" ]; then
      stamp "stopping pod $POD"
      remote "source /etc/rp_environment 2>/dev/null; runpodctl stop pod $POD" && stamp "stop requested" || stamp "COULD NOT STOP THE POD: stop it in the RunPod console"
    fi
    exit 0
  fi
  sleep 60
done
