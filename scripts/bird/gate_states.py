#!/usr/bin/env python
"""Gates from the BIRD 4B sender's hidden state before it writes its note, folds grouped by database.

Table: results/bird-4b-gate/label_table_val.csv (439 validation questions, no question text needed); states:
results/bird-4b-gate/features_val.npz (kenak1/ISAC-data, bird/gate/), h1_layers = the sender's state at the last prompt
token for each of 37 layers, known before it chooses a channel. Same harness, heads and shuffled-feature null as
scripts/bird/gate_embeddings.py; gains are over always sending text.

Run:  python scripts/bird/gate_states.py [layer ...]   (default 9 18 27 36; needs numpy, torch)
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/alfworld"))
import gate_baselines as gb  # noqa: E402
import gate_heads as gh  # noqa: E402

DIR = ROOT / "results/bird-4b-gate"


def main():
    rows = list(csv.DictReader(open(DIR / "label_table_val.csv")))
    z = np.load(DIR / "features_val.npz")
    assert (z["qids"] == np.array([r["qid"] for r in rows])).all()
    col = lambda k: np.array([float(r[k]) for r in rows])
    D = dict(pl=col("latent_p"), pt=col("text_p"), msg=np.unique([r["db_id"] for r in rows], return_inverse=True)[1])
    layers = [int(a) for a in sys.argv[1:]] or [9, 18, 27, 36]
    heads = {"ridge, tuned": gh.ridge_tuned, "PCA 10 + ridge, tuned": lambda *a: gh.ridge_tuned(*a, k=gh.PCS),
             "PCA 10 + logistic": gh.logistic, "PCA 10 + MLP": gh.mlp}
    print(f"{len(rows)} questions, {D['msg'].max() + 1} databases | always latent {100 * D['pl'].mean():.1f}%, "
          f"always text {100 * D['pt'].mean():.1f}%; gains are over always-text\n")
    print(gb.HEADER)
    for layer in layers:
        X = z["h1_layers"][:, layer].astype(np.float32)
        for head, predict in heads.items():
            gb.evaluate(f"{head}: layer {layer}", X, predict, D)


if __name__ == "__main__":
    main()
