#!/usr/bin/env python
"""Gates from the sender's saved hidden states on the ALFWorld 0.5B labels, with folds grouped by sender message.

Table: results/alfworld-0.5b-gate/label_table_text.csv (274 games, seen + unseen); states:
interlat/logs/alfworld-0.5b/gate_labels_t03/sender_states.npz, 896 numbers per game:
  h_prompt  the sender's state at the last prompt token, before it writes the plan (known before choosing a channel)
  h_plan    the sender's state after the plan
Labels: latent_p = share of 4 plays won with the latent channel; text_p = share of the 8 plays won by the two
text actors (cot42, cot43). Same harness, heads and shuffled-feature null as scripts/alfworld/gate_heads.py;
gains are over the better fixed channel. The last two rows are a control: cot42 against cot43 are two runs of the
same text channel, so no state can say which one wins and the gain should be about 0.

Run:  python scripts/alfworld-0.5b/gate_states.py          (needs numpy, torch)
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/alfworld"))
import gate_baselines as gb  # noqa: E402
import gate_heads as gh  # noqa: E402


def main():
    rows = list(csv.DictReader(open(ROOT / "results/alfworld-0.5b-gate/label_table_text.csv")))
    z = np.load(ROOT / "interlat/logs/alfworld-0.5b/gate_labels_t03/sender_states.npz")
    assert (z["games"] == np.array([r["game"] for r in rows])).all()
    col = lambda k: np.array([float(r[k]) for r in rows])
    msg = np.unique([r["message_id"] for r in rows], return_inverse=True)[1]
    D = dict(pl=col("latent_p"), pt=(col("cot42_p") + col("cot43_p")) / 2, msg=msg)
    control = dict(pl=col("cot42_p"), pt=col("cot43_p"), msg=msg)
    inputs = {"prompt state": z["h_prompt"], "plan state": z["h_plan"], "both": np.hstack([z["h_prompt"], z["h_plan"]])}
    heads = {"ridge, tuned": gh.ridge_tuned, "PCA 10 + ridge, tuned": lambda *a: gh.ridge_tuned(*a, k=gh.PCS),
             "PCA 10 + logistic": gh.logistic, "PCA 10 + MLP": gh.mlp}
    print(f"{len(rows)} games, {msg.max() + 1} messages | always latent {100 * D['pl'].mean():.1f}%, "
          f"always text {100 * D['pt'].mean():.1f}%; gains are over the better fixed channel\n")
    print(gb.HEADER)
    for what, X in inputs.items():
        for head, predict in heads.items():
            gb.evaluate(f"{head}: {what}", X, predict, D)
    print("\ncontrol: cot42 vs cot43 (same channel twice)")
    for what in ("prompt state", "plan state"):
        gb.evaluate(f"ridge, tuned: {what}", inputs[what], gh.ridge_tuned, control)


if __name__ == "__main__":
    main()
