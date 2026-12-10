#!/usr/bin/env python
"""Per-word entropy of the sender over each plan that was sent (plan 0), for the games that have answers.

For every message in answers.csv (seen + unseen) and answers_blind.csv this reads the sender's next-token
entropy at each plan token (`note_entropy` in the collection shards; only that tensor is loaded, not the
states) and the token ids from the notes, and decodes each token to its text piece.

Run in the container from interlat/ (safetensors + the tokenizer are there; no GPU):
  python /work/ISAC/scripts/alfworld/entropy_profiles.py
Output: data/alfworld/gate/entropy_profiles.npz
  note_ids [N], qids [N], offsets [N+1], entropy [sum len] float32, token_ids [sum len] int32, pieces [sum len] str
"""
import argparse
import csv
import json
import os

import numpy as np
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", default=["data/alfworld/collect/full", "data/alfworld/collect/blind"])
ap.add_argument("--answers", nargs="+", default=["/work/ISAC/results/alfworld-4b-gate/answers.csv",
                                                 "/work/ISAC/results/alfworld-4b-gate/answers_blind.csv"])
ap.add_argument("--plan", type=int, default=0)
ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B")
ap.add_argument("--out", default="data/alfworld/gate/entropy_profiles.npz")
a = ap.parse_args()

want = set()
for p in a.answers:
    want |= {r["message"] for r in csv.DictReader(open(p))}

note_ids, qids, ents, toks = [], [], [], []
for run in a.runs:
    ids = {}
    ndir = os.path.join(run, "notes")
    for fn in sorted(os.listdir(ndir)):
        for line in open(os.path.join(ndir, fn)):
            n = json.loads(line)
            if n["qid"] in want and n["j"] == a.plan:
                ids[n["id"]] = n
    sdir = os.path.join(run, "states")
    for fn in sorted(os.listdir(sdir)):
        if not fn.endswith(".json"):
            continue
        hits = [e for e in json.load(open(os.path.join(sdir, fn)))["notes"] if e["id"] in ids]
        if not hits:
            continue
        with safe_open(os.path.join(sdir, fn[:-5] + ".safetensors"), "np") as f:
            ent = f.get_tensor("note_entropy")
        for e in hits:
            n = ids.pop(e["id"])
            assert e["len"] == len(n["token_ids"]), e["id"]
            note_ids.append(e["id"]); qids.append(n["qid"])
            ents.append(ent[e["start"]:e["start"] + e["len"]].astype(np.float32))
            toks.append(np.array(n["token_ids"], np.int32))
    assert not ids, f"{len(ids)} notes of {run} have no states"
missing = want - set(qids)
assert not missing, f"{len(missing)} messages not found, e.g. {sorted(missing)[:3]}"

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.tokenizer)
flat = np.concatenate(toks)
pieces = np.array([tok.decode([int(t)]) for t in flat])
offsets = np.concatenate([[0], np.cumsum([len(t) for t in toks])])
np.savez_compressed(a.out, note_ids=np.array(note_ids), qids=np.array(qids), offsets=offsets,
                    entropy=np.concatenate(ents), token_ids=flat, pieces=pieces)
print(f"saved {a.out}: {len(qids)} messages, {len(flat)} tokens, mean entropy {np.concatenate(ents).mean():.4f}")
