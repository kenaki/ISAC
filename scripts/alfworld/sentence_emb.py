#!/usr/bin/env python
"""Sentence-encoder embedding of each game's task text (room description + task line), for the second input
of gate_embed.py. The encoder is all-mpnet-base-v2, the one Shnitzer et al. (arXiv 2309.15789) embed their
inputs with; it is run through transformers with the model's own pooling (mean over tokens, then unit length).

Run in the container from interlat/ (CPU is enough, about a minute):
  python /work/ISAC/scripts/alfworld/sentence_emb.py
Writes data/alfworld/gate/sentence_emb.npz: keys ("full:<qid>" for seen and unseen, "blind:<qid>") and emb.
"""
import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="sentence-transformers/all-mpnet-base-v2")
ap.add_argument("--full", default="data/alfworld/collect/full")
ap.add_argument("--blind", default="data/alfworld/collect/blind")
ap.add_argument("--out", default="data/alfworld/gate/sentence_emb.npz")
a = ap.parse_args()

keys, texts = [], []
for src, run, splits in (("full", a.full, ("seen", "unseen")), ("blind", a.blind, None)):
    path = os.path.join(run, "questions.jsonl")
    if not os.path.exists(path):
        continue
    for l in open(path):
        q = json.loads(l)
        if splits is None or q["split"] in splits:
            keys.append(f"{src}:{q['qid']}")
            texts.append(q["task"])
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModel.from_pretrained(a.model).eval()
out, cut = [], 0
with torch.no_grad():
    for i in range(0, len(texts), 32):
        b = tok(texts[i:i + 32], padding=True, truncation=True, max_length=384, return_tensors="pt")
        cut += int((b["attention_mask"].sum(1) == 384).sum())
        h = model(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        e = (h * m).sum(1) / m.sum(1)
        out.append(torch.nn.functional.normalize(e, dim=1).numpy())
emb = np.concatenate(out).astype(np.float32)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
np.savez(a.out, keys=np.array(keys), emb=emb)
print(f"{len(keys)} task texts -> {a.out} {emb.shape}; {cut} reached the encoder's 384-token limit")
