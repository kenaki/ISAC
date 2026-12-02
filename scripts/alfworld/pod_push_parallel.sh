#!/usr/bin/env bash
# Send big files to a pod as 32 MB chunks over many ssh connections at once.
# For a route where one connection is slow but connections add up (2026-12-02: 0.1 MB/s per connection
# from the Spark to a pod whose own network did 55 MB/s; rsync over one connection would have taken hours).
# The files are verified afterwards by `pod_rollout.sh upload`, which compares SHA-256 on both sides.
#
#   bash scripts/alfworld/pod_push_parallel.sh <ip> <port> <file> [<file> ...]      # from ~/ISAC, paths relative to it
#   P=96 connections at once (default); WORK=<folder> for the chunk list and the progress file
# Rerunning continues: chunks listed in $WORK/done.txt are skipped (the list is kept per pod address).
set -euo pipefail
IP=${1:?pod ip}; PORT=${2:?ssh port}; shift 2
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
REMOTE=${REMOTE:-/workspace/ISAC}
WORK=${WORK:-$ROOT/interlat/logs/alfworld/rollout/push_parallel/${IP}_$PORT}   # progress is per pod
P=${P:-96}
SSH="ssh -p $PORT -i ${KEY:-$HOME/.ssh/id_ed25519} -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=15 -o ServerAliveCountMax=8 root@$IP"
mkdir -p "$WORK"; touch "$WORK/done.txt"

if [[ ${1:-} == --chunk ]]; then   # worker: one chunk, retried
  f=$2; k=$3
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    sleep $((RANDOM % 6))
    if dd if="$f" bs=4M skip=$((k * 8)) count=8 status=none |
       $SSH "dd of=$REMOTE/$f bs=4M seek=$((k * 8)) conv=notrunc iflag=fullblock status=none"; then
      echo "$f $k" >> "$WORK/done.txt"; exit 0
    fi
  done
  echo "FAILED $f $k" >> "$WORK/failed.txt"; exit 1
fi

prep=""; : > "$WORK/jobs.txt"
for f in "$@"; do
  sz=$(stat -c %s "$f"); n=$(((sz + 33554431) / 33554432))
  prep+="mkdir -p $REMOTE/$(dirname "$f"); [ \"\$(stat -c %s $REMOTE/$f 2>/dev/null)\" = $sz ] || truncate -s $sz $REMOTE/$f; "
  for ((k = 0; k < n; k++)); do echo "$f $k"; done >> "$WORK/jobs.txt"
done
$SSH "$prep"
grep -vxFf "$WORK/done.txt" "$WORK/jobs.txt" | shuf > "$WORK/todo.txt" || true
echo "[$(date -u +%FT%TZ)] $(wc -l < "$WORK/todo.txt") of $(wc -l < "$WORK/jobs.txt") chunks to send, $P at once"
rm -f "$WORK/failed.txt"
xargs -a "$WORK/todo.txt" -P "$P" -L 1 bash "$0" "$IP" "$PORT" --chunk || true
left=$(grep -vxFf "$WORK/done.txt" "$WORK/jobs.txt" | wc -l || true)
echo "[$(date -u +%FT%TZ)] chunks left: $left"
[[ $left == 0 ]] || exit 1
# same modification times as here, so rsync and the checksum step of pod_rollout.sh see finished files
for f in "$@"; do $SSH "touch -d @$(stat -c %Y "$f") $REMOTE/$f"; done
echo "[$(date -u +%FT%TZ)] all chunks sent: now run pod_rollout.sh upload, which verifies the checksums"
