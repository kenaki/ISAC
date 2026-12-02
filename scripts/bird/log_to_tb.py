#!/usr/bin/env python
"""Turn a trainer log into TensorBoard scalars: the loss parts the trainer only prints, and (for
runs launched with --report_to none) the loss itself.

  python /work/ISAC/scripts/bird/log_to_tb.py <log> <out_dir> [--accum 8] [--ranks 1]
                                              [--eval_every 250] [--terms_only]

Scalars
  train/loss, train/grad_norm, train/learning_rate   every logging step (skipped with --terms_only)
  terms/sep, terms/align, terms/ce, terms/w_sep, terms/w_align
      the latent actor's three loss parts. Every process prints its mean over 80 training forwards:
      80 / accum optimizer steps. With several GPUs each one prints, so --ranks lines are averaged.
  mix/all_text, mix/mixed, mix/all_latent             slot kinds over the same window (summed over GPUs)
  eval_terms/ce, eval_terms/align, eval_terms/sep     the validation breakdown the trainer prints
      (each process reports its last validation batch, so these are noisy)
Rerun it to refresh; the output folder is rewritten.
"""
import argparse
import ast
import re
import shutil

from torch.utils.tensorboard import SummaryWriter

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("out")
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--ranks", type=int, default=1)
ap.add_argument("--eval_every", type=int, default=250)
ap.add_argument("--terms_only", action="store_true")
a = ap.parse_args()

text = open(a.log, errors="replace").read().replace("\r", "\n")
shutil.rmtree(a.out, ignore_errors=True)
w = SummaryWriter(a.out)
n_loss = 0
if not a.terms_only:
    steps = [int(s) for s in re.findall(r"Step (\d+) - Loss:", text)]
    dicts = [ast.literal_eval(d) for d in re.findall(r"\{'loss': [^}]*\}", text)]
    n_loss = len(dicts)
    for i, d in enumerate(dicts):
        step = steps[i] if i < len(steps) else (i + 1)
        for k in ("loss", "grad_norm", "learning_rate"):
            if k in d:
                w.add_scalar(f"train/{k}", d[k], step)


def groups(rows):
    return [rows[i:i + a.ranks] for i in range(0, len(rows) - a.ranks + 1, a.ranks)]


per = 80 // a.accum  # optimizer steps between two prints
terms = re.findall(r"\[loss terms\] sep=([\d.eE+-]+) w_sep=([\d.eE+-]+) align=([\d.eE+-]+) "
                   r"w_align=([\d.eE+-]+) ce=([\d.eE+-]+)", text)
for g, rows in enumerate(groups(terms), 1):
    for j, name in enumerate(("sep", "w_sep", "align", "w_align", "ce")):
        w.add_scalar(f"terms/{name}", sum(float(r[j]) for r in rows) / len(rows), g * per)
mix = re.findall(r"\[mix ratios\] all_text=(\d+) mixed=(\d+) all_latent=(\d+)", text)
for g, rows in enumerate(groups(mix), 1):
    for j, name in enumerate(("all_text", "mixed", "all_latent")):
        w.add_scalar(f"mix/{name}", sum(int(r[j]) for r in rows), g * per)
for key, name in (("eval_ce_loss", "ce"), ("eval_plan_similarity", "align"), ("eval_random_contrast", "sep")):
    vals = [float(v) for v in re.findall(rf"{key}: ([\d.]+\d)", text)]
    for g, rows in enumerate(groups(vals), 1):
        w.add_scalar(f"eval_terms/{name}", sum(rows) / len(rows), g * a.eval_every)
w.close()
print(f"[tb] {n_loss} loss points, {len(groups(terms))} loss-part points -> {a.out}")
