#!/usr/bin/env python
"""Embed the text columns of the ALFWorld 4B label table with a small frozen sentence model (bge-small).

Reads results/alfworld-4b-gate-sampled/label_table.csv (goal, room_text, plan) and writes
results/alfworld-4b-gate-sampled/bge_small.npz with one [games, 384] array per column, rows in table order.
Each vector is the model's [CLS] state, length-normalised (the model's recommended pooling). Inputs longer than
512 tokens are cut off; the script prints how many are.
With --chunked, a long input is split into pieces of at most 510 tokens, each piece is embedded, and the
piece vectors are averaged (then length-normalised); written to bge_small_chunked.npz.

First run downloads BAAI/bge-small-en-v1.5 (about 130 MB) from huggingface.co.
Run with a Python that has torch and transformers:  python3 scripts/alfworld/embed_text.py
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "BAAI/bge-small-en-v1.5"
DIR = Path(__file__).resolve().parents[2] / "results/alfworld-4b-gate-sampled"
COLUMNS = ("goal", "room_text", "plan")


@torch.no_grad()
def embed(texts, tok, model, chunked):
    out = {}
    for t in sorted(set(texts)):                       # games that share a message share their text
        ids = tok(t, add_special_tokens=False)["input_ids"]
        pieces = [ids[i:i + 510] for i in range(0, len(ids), 510)] if chunked else [ids[:510]]
        vs = [model(input_ids=torch.tensor([[tok.cls_token_id] + p + [tok.sep_token_id]])).last_hidden_state[0, 0]
              for p in pieces]
        v = torch.stack(vs).mean(0) if chunked else vs[0]
        out[t] = (v / v.norm()).numpy(), len(ids) > 510
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunked", action="store_true", help="embed every 510-token piece and average")
    chunked = ap.parse_args().chunked
    rows = list(csv.DictReader(open(DIR / "label_table.csv")))
    tok, model = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).eval()
    arrays = {}
    for col in COLUMNS:
        emb = embed([r[col] for r in rows], tok, model, chunked)
        arrays[col] = np.stack([emb[r[col]][0] for r in rows])
        print(f"{col}: {len(emb)} distinct texts, {sum(long for _, long in emb.values())} longer than 510 tokens")
    out = DIR / ("bge_small_chunked.npz" if chunked else "bge_small.npz")
    np.savez(out, **arrays)
    print(f"wrote {out}", {k: v.shape for k, v in arrays.items()})


if __name__ == "__main__":
    main()
