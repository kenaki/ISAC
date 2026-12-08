#!/usr/bin/env python
"""Gates from the sender's numeric features on the BIRD label table, with folds grouped by database.

Table: results/bird-4b-gate/label_table_val.csv (scripts/bird/build_label_table.py): 439 held-out questions,
67 databases, latent_p and text_p = share of the sender's 4 notes answered correctly by each channel's actor.
Scoring, cross-fitting and the shuffled-feature null are the ALFWorld harness (scripts/alfworld/gate_baselines.py):
  - 5 folds over databases, so a question is scored by a gate that never saw its database; repeated 20 times
  - gain = the gate's win rate minus always sending the better channel (text here), in points, with a 95% range
    from resampling databases
  - shuffled: the same pipeline with the questions' features dealt out at random; p = share of shuffles that
    did as well as the real features
Features are what the sender knows before it writes (gate_features.py). A database lookup is not run: the folds
hold out whole databases, so a lookup could only learn the overall average.

Run:  python scripts/bird/gate_baselines.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "alfworld"))
import gate_baselines as gb  # noqa: E402
import gate_heads as gh  # noqa: E402

TABLE = Path(__file__).resolve().parents[2] / "results/bird-4b-gate/label_table_val.csv"


def main():
    rows = list(csv.DictReader(open(TABLE)))
    col = lambda k: np.array([float(r[k]) for r in rows])
    D = dict(pl=col("latent_p"), pt=col("text_p"), msg=np.unique([r["db_id"] for r in rows], return_inverse=True)[1])
    gb.SHUFFLES = 100
    print(f"{len(rows)} questions, {D['msg'].max() + 1} databases | always latent {100 * D['pl'].mean():.1f}%, "
          f"always text {100 * D['pt'].mean():.1f}%; gains are over always-text\n")

    schema = np.c_[np.log(col("prompt_tokens")), col("n_tables"), np.log(col("n_columns"))]
    question = np.c_[col("question_words"), np.log1p(col("hint_chars"))]
    entropy = col("h1_entropy")[:, None]
    everything = np.hstack([schema, question, entropy])
    ridge1 = lambda Xtr, ytr, Xte, g: gb.ridge(Xtr, ytr, Xte, 1.0)
    gates = {"ridge: schema size (tokens, tables, columns)": (schema, ridge1),
             "ridge: question (words, hint length)": (question, ridge1),
             "ridge: sender entropy before the note": (entropy, ridge1),
             "ridge: all six": (everything, ridge1),
             "ridge, tuned: all six": (everything, gh.ridge_tuned),
             "logistic: all six": (everything, gh.logistic)}
    print(gb.HEADER)
    for name, (X, predict) in gates.items():
        gb.evaluate(name, X, predict, D, shuffle=lambda X, msg: X[gb.rng.permutation(len(X))])


if __name__ == "__main__":
    main()
