#!/usr/bin/env python
"""Turn a trainer log into TensorBoard scalars (for runs launched with --report_to none,
and for the loss terms the trainer only prints).

  python /work/ISAC/scripts/bird/log_to_tb.py logs/bird/smoke_latent.log runs/bird-4b-smoke-latent/tb

Scalars: train/loss, train/grad_norm, train/learning_rate (every logging step),
terms/sep, terms/align, terms/ce, terms/w_sep, terms/w_align (printed every 80 forwards = 10
optimizer steps at accumulation 8), mix/all_text, mix/mixed, mix/all_latent, eval/*.
Rerun it to refresh; the output folder is rewritten.
"""
import ast
import re
import shutil
import sys

from torch.utils.tensorboard import SummaryWriter

log, out = sys.argv[1], sys.argv[2]
accum = int(sys.argv[3]) if len(sys.argv) > 3 else 8
text = open(log, errors="replace").read().replace("\r", "\n")
shutil.rmtree(out, ignore_errors=True)
w = SummaryWriter(out)

steps = [int(s) for s in re.findall(r"Step (\d+) - Loss:", text)]
dicts = [ast.literal_eval(d) for d in re.findall(r"\{'loss': [^}]*\}", text)]
for i, d in enumerate(dicts):
    step = steps[i] if i < len(steps) else (i + 1)
    for k in ("loss", "grad_norm", "learning_rate"):
        if k in d:
            w.add_scalar(f"train/{k}", d[k], step)
terms = re.findall(r"\[loss terms\] sep=([\d.eE+-]+) w_sep=([\d.eE+-]+) align=([\d.eE+-]+) "
                   r"w_align=([\d.eE+-]+) ce=([\d.eE+-]+)", text)
per = 80 // accum  # optimizer steps between two prints
for i, t in enumerate(terms, 1):
    for name, v in zip(("sep", "w_sep", "align", "w_align", "ce"), t):
        w.add_scalar(f"terms/{name}", float(v), i * per)
for i, m in enumerate(re.findall(r"\[mix ratios\] all_text=(\d+) mixed=(\d+) all_latent=(\d+)", text), 1):
    for name, v in zip(("all_text", "mixed", "all_latent"), m):
        w.add_scalar(f"mix/{name}", int(v), i * per)
for d in re.findall(r"\{'eval_loss': [^}]*\}", text):
    d = ast.literal_eval(d)
    step = steps[-1] if steps else 0
    for k, v in d.items():
        if isinstance(v, (int, float)):
            w.add_scalar(f"eval/{k[5:] if k.startswith('eval_') else k}", v, step)
w.close()
print(f"[tb] {len(dicts)} loss points, {len(terms)} loss-term points -> {out}")
