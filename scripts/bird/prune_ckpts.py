#!/usr/bin/env python
"""Keep a run's disk use small: only the best finished checkpoint so far stays, in one copy.

  python scripts/bird/prune_ckpts.py <run> [--final]        (run from interlat/)

A checkpoint is finished when the trainer's last file (prepended_config.json) is there and, unless
--final, has not changed for 90 seconds. For finished checkpoints:
  - pytorch_model.bin is removed (the same weights are in the model*.safetensors + hidden_mha_state.pt
    that the scoring script reads);
  - every checkpoint with a known validation loss that is not the lowest so far is removed.
--final (after training) also removes the weights saved in the run's top folder, which are the last
step's and are already in checkpoint-<last> if that one is the best. Logs, configs and TensorBoard
files are never touched. Prints what it did.

KEEP_STEPS="1000 2000 3000" (env) names checkpoints that are never removed, for benches where the
validation loss does not decide which checkpoint is best (ALFWorld: the rollouts do).
"""
import glob
import json
import os
import shutil
import sys
import time

run, final = sys.argv[1], "--final" in sys.argv
keep_steps = {int(x) for x in os.environ.get("KEEP_STEPS", "").split()}
root = f"runs/{run}"


def step(c):
    return int(os.path.basename(c).split("-")[1])


done = []
for c in sorted(glob.glob(f"{root}/checkpoint-*"), key=step):
    last = os.path.join(c, "prepended_config.json")
    if os.path.exists(last) and os.path.exists(os.path.join(c, "trainer_state.json")) \
            and glob.glob(c + "/model*.safetensors") and (final or time.time() - os.path.getmtime(last) > 90):
        done.append(c)
if not done:
    sys.exit(0)
for c in done:
    b = os.path.join(c, "pytorch_model.bin")
    if os.path.exists(b):
        os.remove(b)
        print(f"[prune] removed duplicate {b}")
hist = json.load(open(os.path.join(done[-1], "trainer_state.json")))["log_history"]
loss = {h["step"]: h["eval_loss"] for h in hist if "eval_loss" in h}
scored = [c for c in done if step(c) in loss]
if scored:
    best = min(scored, key=lambda c: loss[step(c)])
    for c in scored:
        if c != best and step(c) not in keep_steps:
            shutil.rmtree(c)
            print(f"[prune] removed {c} (validation loss {loss[step(c)]:.4f} > {loss[step(best)]:.4f} at step {step(best)})")
    if final:
        for f in glob.glob(f"{root}/pytorch_model.bin") + glob.glob(f"{root}/model*.safetensors") \
                + glob.glob(f"{root}/hidden_mha_state.pt"):
            os.remove(f)
            print(f"[prune] removed last-step copy {f}")
        print(f"[prune] kept {best} (validation loss {loss[step(best)]:.4f})")
