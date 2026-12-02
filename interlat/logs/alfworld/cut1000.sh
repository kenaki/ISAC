#!/usr/bin/env bash
# One-off driver, run on the pod as /workspace/cut1000.sh (2026-12-02, Ken: "Cut it 1000").
# The latent actor was stopped by hand after its step-1000 checkpoint (validation loss rising since step 750).
# This runs the text actor the same way: the same 3,000-step learning-rate schedule (so the two actors stay
# comparable step for step), stopped once checkpoint-1000 is saved and trimmed. It then writes the two lines
# scripts/bird/pod_fetch.sh on the Spark waits for ("train <run> finished" and "ALL DONE").
# If training dies by itself, pod_train.sh has written its FAILED line and nothing is added here.
set -uo pipefail
cd /workspace/ISAC/interlat
RUN=alfworld-4b-nogoal-text-s1
S=logs/alfworld/pod_all_stages.log
C=runs/$RUN/checkpoint-1000
PL=logs/alfworld/train_${RUN}_prune.log
export GOAL=hidden KEEP_STEPS="250 500 1000"
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }

bash /workspace/ISAC/scripts/alfworld/pod.sh train text 1 2>&1 | tee -a "$S" &
sleep 30
cut=
while true; do
  if [ -f "$C/prepended_config.json" ] && ls "$C"/model*.safetensors >/dev/null 2>&1 && [ ! -e "$C/pytorch_model.bin" ] \
     && grep -q "removed duplicate $C/pytorch_model.bin" "$PL" 2>/dev/null; then cut=1; break; fi
  if ! pgrep -f "pod_train.sh text" >/dev/null; then break; fi
  sleep 20
done
if [ -z "$cut" ]; then stamp "cut1000: training ended before checkpoint-1000 was ready; nothing written. Stage log:"; tail -3 "$S"; exit 1; fi

stamp "cut1000: checkpoint-1000 is saved and trimmed, stopping the text actor at step $(tr '\r' '\n' < logs/alfworld/train_$RUN.log | grep -aoE '[0-9]+/3000 \[' | tail -1 | cut -d/ -f1)"
pkill -f "pod_train.sh text"          # the wrapper first, so it does not report the kill as a failure
sleep 1
pkill -f "torch.distributed.run"; sleep 5; pkill -f "core_training/train.py"
for i in $(seq 30); do pgrep -f "core_training/train.py" >/dev/null || break; sleep 2; done
pkill -9 -f "core_training/train.py" 2>/dev/null
for i in $(seq 30); do pgrep -f "prune_ckpts.py" >/dev/null || break; sleep 2; done
source /workspace/venv/bin/activate
python /workspace/ISAC/scripts/bird/prune_ckpts.py "$RUN" --final | tee -a "$PL"
if grep -q FAILED "$S"; then stamp "cut1000: the stage log has a FAILED line, not marking the run finished"; exit 1; fi
if ! ls "$C"/model*.safetensors >/dev/null 2>&1; then stamp "cut1000: checkpoint-1000 has no weights, not marking the run finished"; exit 1; fi
echo "[$(date -u +%FT%TZ)] train $RUN finished; stopped by hand after step 1000 (run length cut from 3000 to 1000); checkpoints: $(ls -d runs/$RUN/checkpoint-* | wc -l), size $(du -sh runs/$RUN | cut -f1)" >> "$S"
echo "[$(date -u +%FT%TZ)] ALL DONE (both actors cut at step 1000)" >> /workspace/pod_all.log
stamp "cut1000: done"; tail -2 "$S"
