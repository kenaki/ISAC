#!/usr/bin/env python
"""Embed the text columns of the ALFWorld 4B label table with Qwen3-Embedding-0.6B (same layout as embed_text.py).

Reads results/alfworld-4b-gate-sampled/label_table.csv (goal, room_text, plan) and writes qwen3_0p6b.npz there:
one [games, 1024] array per column, table order. Last-layer state at the last token (the tokenizer appends
<|endoftext|>), length-normalised, no instruction prefix. The model reads up to 8192 tokens, so no plan is cut or
chunked; the script prints the longest input per column.
Run with transformers >= 4.51:  python3 scripts/alfworld/embed_qwen.py
"""
import csv
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "Qwen/Qwen3-Embedding-0.6B"
DIR = Path(__file__).resolve().parents[2] / "results/alfworld-4b-gate-sampled"
COLUMNS = ("goal", "room_text", "plan")


@torch.no_grad()
def embed(texts, tok, model):
    out, longest = {}, 0
    for t in sorted(set(texts)):                       # games that share a message share their text
        enc = tok(t, return_tensors="pt", truncation=True, max_length=8192)
        longest = max(longest, enc["input_ids"].shape[1])
        v = model(**enc).last_hidden_state[0, -1].float()
        out[t] = (v / v.norm()).numpy()
    return out, longest


def main():
    rows = list(csv.DictReader(open(DIR / "label_table.csv")))
    tok, model = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).eval()
    arrays = {}
    for col in COLUMNS:
        emb, longest = embed([r[col] for r in rows], tok, model)
        arrays[col] = np.stack([emb[r[col]] for r in rows])
        print(f"{col}: {len(emb)} distinct texts, longest {longest} tokens", flush=True)
    np.savez(DIR / "qwen3_0p6b.npz", **arrays)
    print("wrote", DIR / "qwen3_0p6b.npz", {k: v.shape for k, v in arrays.items()})


if __name__ == "__main__":
    main()
