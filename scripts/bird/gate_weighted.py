#!/usr/bin/env python
"""BIRD embedding gates with the latent-better questions weighted up (they are 8% of the questions).

Same table, embeddings, harness and scoring as gate_embeddings.py. Two heads on the 10 main directions of the
embedding, each fitted on the training databases of a fold only:
  logistic, balanced   "does latent win?"; wins weighted by the size of the lead, then latent-wins and text-wins
                       made to weigh the same in total (so the head no longer starts out at "always text")
  ridge, weighted      squared error on D = latent_p - text_p, every question with D > 0 counted
                       (text-wins / latent-wins) times, i.e. about 5 times
Latent is sent when the output is above 0.

Run:  python scripts/bird/gate_weighted.py [embeddings.npz, default bge_small.npz]   (needs numpy, torch)
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "alfworld"))
import gate_baselines as gb  # noqa: E402
import gate_heads as gh  # noqa: E402

DIR = Path(__file__).resolve().parents[2] / "results/bird-4b-gate"


def ridge_weighted(Xtr, ytr, Xte, g, alpha=10.0):
    A, B = gh.standardise(*gh.project(Xtr, Xte, gh.PCS))
    w = np.where(ytr > 0, (ytr < 0).sum() / max((ytr > 0).sum(), 1), 1.0)
    A1, B1 = np.c_[A, np.ones(len(A))], np.c_[B, np.ones(len(B))]
    reg = alpha * np.eye(A1.shape[1])
    reg[-1, -1] = 0                                                   # the intercept is not penalised
    return B1 @ np.linalg.solve(A1.T @ (A1 * w[:, None]) + reg, A1.T @ (w * ytr))


def main():
    rows = list(csv.DictReader(open(DIR / "label_table_val_text.csv")))
    col = lambda k: np.array([float(r[k]) for r in rows])
    D = dict(pl=col("latent_p"), pt=col("text_p"), msg=np.unique([r["db_id"] for r in rows], return_inverse=True)[1])
    E = np.load(DIR / (sys.argv[1] if len(sys.argv) > 1 else "bge_small.npz"))
    inputs = {"question": E["question"], "hint": E["evidence"],
              "question + hint": np.hstack([E["question"], E["evidence"]]) / np.sqrt(2)}
    heads = {"PCA 10 + logistic, balanced": lambda *a: gh.logistic(*a, balance=True),
             "PCA 10 + ridge, weighted": ridge_weighted}
    print(f"{len(rows)} questions | always latent {100 * D['pl'].mean():.1f}%, always text {100 * D['pt'].mean():.1f}%; "
          f"gains are over always-text\n")
    print(gb.HEADER)
    for what, X in inputs.items():
        for head, predict in heads.items():
            gb.evaluate(f"{head}: {what}", X, predict, D, shuffle=lambda X, msg: X[gb.rng.permutation(len(X))])


if __name__ == "__main__":
    main()
