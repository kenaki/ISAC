#!/usr/bin/env python
"""Embed the BIRD question and hint text with bge-small (same recipe as scripts/alfworld/embed_text.py).

Reads results/bird-4b-gate/label_table_val_text.csv and writes results/bird-4b-gate/bge_small.npz with one
[questions, 384] array per column (question, evidence), rows in table order, [CLS] state, unit length.
Run with a Python that has torch and transformers:  python3 scripts/bird/embed_text.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "alfworld"))
from embed_text import MODEL, embed  # noqa: E402

DIR = Path(__file__).resolve().parents[2] / "results/bird-4b-gate"


def main():
    rows = list(csv.DictReader(open(DIR / "label_table_val_text.csv")))
    tok, model = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).eval()
    arrays = {}
    for col in ("question", "evidence"):
        emb = embed([r[col] for r in rows], tok, model, chunked=False)
        arrays[col] = np.stack([emb[r[col]][0] for r in rows])
        print(f"{col}: {len(emb)} distinct texts, {sum(long for _, long in emb.values())} longer than 510 tokens")
    np.savez(DIR / "bge_small.npz", **arrays)
    print("wrote", DIR / "bge_small.npz", {k: v.shape for k, v in arrays.items()})


if __name__ == "__main__":
    main()
