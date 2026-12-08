#!/usr/bin/env python
"""Embed the BIRD question and hint text with Qwen3-Embedding-0.6B (same table and layout as embed_text.py).

Writes results/bird-4b-gate/qwen3_0p6b.npz: [questions, 1024] per column (question, evidence), table order.
Pooling as the model card says: the last layer's state at the last token (the tokenizer appends <|endoftext|>),
length-normalised. No instruction prefix. Needs transformers >= 4.51; first run downloads about 1.2 GB.
Run:  python3 scripts/bird/embed_qwen.py
"""
import csv
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "Qwen/Qwen3-Embedding-0.6B"
DIR = Path(__file__).resolve().parents[2] / "results/bird-4b-gate"


@torch.no_grad()
def embed(texts, tok, model):
    out = {}
    for t in sorted(set(texts)):
        v = model(**tok(t, return_tensors="pt", truncation=True, max_length=8192)).last_hidden_state[0, -1].float()
        out[t] = (v / v.norm()).numpy()
    return out


def main():
    rows = list(csv.DictReader(open(DIR / "label_table_val_text.csv")))
    tok, model = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).eval()
    arrays = {}
    for col in ("question", "evidence"):
        emb = embed([r[col] for r in rows], tok, model)
        arrays[col] = np.stack([emb[r[col]] for r in rows])
    np.savez(DIR / "qwen3_0p6b.npz", **arrays)
    print("wrote", DIR / "qwen3_0p6b.npz", {k: v.shape for k, v in arrays.items()})


if __name__ == "__main__":
    main()
