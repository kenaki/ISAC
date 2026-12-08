#!/usr/bin/env python
"""Gates from the bge-small embeddings of the BIRD question and hint, folds grouped by database.

Table: results/bird-4b-gate/label_table_val_text.csv (scripts/bird/add_question_text.py), embeddings from
scripts/bird/embed_text.py. Same harness and heads as the ALFWorld runs (scripts/alfworld/gate_baselines.py,
gate_heads.py); gains are over always sending the better fixed channel (text here), shuffled null = the
questions' embeddings dealt out at random.

Run:  python scripts/bird/gate_embeddings.py [embeddings.npz, default bge_small.npz]   (needs numpy, torch)
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "alfworld"))
import gate_baselines as gb  # noqa: E402
import gate_heads as gh  # noqa: E402

DIR = Path(__file__).resolve().parents[2] / "results/bird-4b-gate"


def main():
    rows = list(csv.DictReader(open(DIR / "label_table_val_text.csv")))
    col = lambda k: np.array([float(r[k]) for r in rows])
    D = dict(pl=col("latent_p"), pt=col("text_p"), msg=np.unique([r["db_id"] for r in rows], return_inverse=True)[1])
    E = np.load(DIR / (sys.argv[1] if len(sys.argv) > 1 else "bge_small.npz"))
    inputs = {"question": E["question"], "hint": E["evidence"],
              "question + hint": np.hstack([E["question"], E["evidence"]]) / np.sqrt(2)}
    heads = {"ridge (penalty 100)": lambda Xtr, ytr, Xte, g: gb.ridge(Xtr, ytr, Xte, 100.0),
             "ridge, tuned": gh.ridge_tuned, "PCA 10 + ridge, tuned": lambda *a: gh.ridge_tuned(*a, k=gh.PCS),
             "PCA 10 + logistic": gh.logistic, "PCA 10 + MLP": gh.mlp}
    print(f"{len(rows)} questions, {D['msg'].max() + 1} databases | always latent {100 * D['pl'].mean():.1f}%, "
          f"always text {100 * D['pt'].mean():.1f}%; gains are over always-text\n")
    print(gb.HEADER)
    for what, X in inputs.items():
        for head, predict in heads.items():
            gb.evaluate(f"{head}: {what}", X, predict, D, shuffle=lambda X, msg: X[gb.rng.permutation(len(X))])


if __name__ == "__main__":
    main()
