#!/usr/bin/env python
"""The switch gate's inputs, one row per question x note, from a finished collection.

Everything here is known at the sender before anything is sent, so the gate may use it. Nothing here
uses the gold SQL or an actor's output (those are labels, joined later from eval_actor.py's rows).

  python /work/ISAC/scripts/bird/gate_features.py --run_dir data/bird/collect/full --split dev \
      --out_csv /work/ISAC/results/bird-4b-gate/features_dev.csv --out_npz data/bird/gate/features_dev.npz

Scalar features (CSV)
  before the note is written (same for the 4 notes of a question)
    prompt_tokens      length of the sender's prompt (instruction + schema + hint + question)
    question_words     words in the question
    hint_chars         characters in the evidence hint (0 = no hint)
    n_tables, n_columns   size of the database schema
    h1_entropy         sender's uncertainty about its first word (nats), the proposal's entropy gate
  after the note is written
    note_tokens        length of the note
    ent_mean, ent_max, ent_std   the sender's next-token uncertainty along the note
    ent_first8         mean uncertainty over the first 8 note tokens
    ent_frac_gt1       share of note positions where the sender was unsure (entropy > 1 nat)
    state_norm         mean length of the note's state vectors
    mentions_hint, attempts   note flags from the collection
Vector features (NPZ, float16)
    h1_layers [Q, 37, 2560]   the sender's state at the last prompt token, every layer (pre-note)
    note_mean [N, 2560]       mean of the note's last-layer states (post-note)
    note_last [N, 2560]       the note's final state
  with qids [Q] and note_ids [N] giving the row order.
"""
import argparse
import csv
import json
import os
import sqlite3
from collections import defaultdict

import numpy as np
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--run_dir", default="data/bird/collect/full")
ap.add_argument("--split", default="dev", choices=["dev", "train"])
ap.add_argument("--qid_file", default="")
ap.add_argument("--out_csv", required=True)
ap.add_argument("--out_npz", required=True)
a = ap.parse_args()

qs = [json.loads(l) for l in open(os.path.join(a.run_dir, "questions.jsonl"))]
qs = [q for q in qs if q["split"] == a.split]
if a.qid_file:
    want = {l.strip() for l in open(a.qid_file) if l.strip()}
    qs = [q for q in qs if q["qid"] in want]
notes = defaultdict(dict)
ndir = os.path.join(a.run_dir, "notes")
for fn in sorted(os.listdir(ndir)):
    if fn.endswith(".jsonl"):
        for l in open(os.path.join(ndir, fn)):
            n = json.loads(l)
            notes[n["qid"]][n["j"]] = n
sdir = os.path.join(a.run_dir, "states")
q_at, n_at = {}, {}
for fn in sorted(os.listdir(sdir)):
    if fn.endswith(".json"):
        idx = json.load(open(os.path.join(sdir, fn)))
        shard = os.path.join(sdir, fn[:-5] + ".safetensors")
        for pos, qid in enumerate(idx["questions"]):
            q_at[qid] = (shard, pos)
        for e in idx["notes"]:
            n_at[e["id"]] = (e["start"], e["len"])

schema = {}


def db_size(path):
    if path not in schema:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        schema[path] = (len(tables), sum(len(con.execute(f'PRAGMA table_info("{t}")').fetchall()) for t in tables))
        con.close()
    return schema[path]


by_shard = defaultdict(list)
for q in qs:
    by_shard[q_at[q["qid"]][0]].append(q)
rows, qids, note_ids, h1s, means, lasts = [], [], [], [], [], []
for shard in sorted(by_shard):
    with safe_open(shard, "np") as f:
        h1_layers, h1_ent = f.get_tensor("h1_layers"), f.get_tensor("h1_entropy")
        states, ent = f.get_slice("note_states"), f.get_tensor("note_entropy")
        for q in by_shard[shard]:
            pos = q_at[q["qid"]][1]
            n_t, n_c = db_size(q["db_path"])
            qids.append(q["qid"])
            h1s.append(h1_layers[pos].astype(np.float16))
            pre = {"qid": q["qid"], "split": q["split"], "db_id": q["db_id"], "difficulty": q.get("difficulty") or "",
                   "prompt_tokens": q["prompt_tokens"], "question_words": len(q["question"].split()),
                   "hint_chars": len(q["evidence"] or ""), "n_tables": n_t, "n_columns": n_c,
                   "h1_entropy": round(float(h1_ent[pos]), 5)}
            for j in sorted(notes[q["qid"]]):
                n = notes[q["qid"]][j]
                start, length = n_at[n["id"]]
                e = ent[start:start + length]
                s = states[start:start + length]
                note_ids.append(n["id"])
                means.append(s.mean(0).astype(np.float16))
                lasts.append(s[-1].astype(np.float16))
                rows.append({**pre, "j": j, "note_id": n["id"], "note_tokens": length,
                             "ent_mean": round(float(e.mean()), 5), "ent_max": round(float(e.max()), 5),
                             "ent_std": round(float(e.std()), 5), "ent_first8": round(float(e[:8].mean()), 5),
                             "ent_frac_gt1": round(float((e > 1.0).mean()), 5),
                             "state_norm": round(float(np.linalg.norm(s, axis=1).mean()), 3),
                             "mentions_hint": int(n["flags"]["mentions_hint"]), "attempts": n["attempts"]})
os.makedirs(os.path.dirname(os.path.abspath(a.out_csv)), exist_ok=True)
os.makedirs(os.path.dirname(os.path.abspath(a.out_npz)), exist_ok=True)
with open(a.out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
np.savez(a.out_npz, qids=np.array(qids), note_ids=np.array(note_ids), h1_layers=np.stack(h1s),
         note_mean=np.stack(means), note_last=np.stack(lasts))
print(f"[gate features] {len(qids)} questions, {len(rows)} notes -> {a.out_csv} ({len(rows[0])} columns), {a.out_npz}")
