#!/usr/bin/env python
"""Print the saved checkpoint of a run with the lowest validation loss.

  python scripts/bird/best_step.py bird-4b-latent-s1      (run from interlat/)
"""
import glob
import json
import os
import sys

run = sys.argv[1]
saved = {int(os.path.basename(c).split("-")[1]) for c in glob.glob(f"runs/{run}/checkpoint-*")
         if glob.glob(c + "/model*.safetensors")}
states = sorted(glob.glob(f"runs/{run}/checkpoint-*/trainer_state.json"),
                key=lambda p: int(p.split("checkpoint-")[1].split("/")[0]))
hist = json.load(open(states[-1]))["log_history"]
ev = {h["step"]: h["eval_loss"] for h in hist if "eval_loss" in h and h["step"] in saved}
best = min(ev, key=ev.get)
if "-v" in sys.argv:
    print({k: round(v, 4) for k, v in sorted(ev.items())}, file=sys.stderr)
print(best)
