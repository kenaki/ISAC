#!/usr/bin/env python
"""Stage 4 of the BIRD pipeline: Interlat training files from a finished collection.

Writes, under <out>:
  data.json   Interlat `--data_path`: one item per question, id + two-turn conversation
              (human = actor prompt with the question, gpt = gold SQL in a sql block)
  hidden/     Interlat `--hidden_data`: data.parquet with the released columns
              task, task_id, plan (the note's text), hidden_state [L, 2560] float32
  meta.json   what was kept and dropped, and the settings

One note per question, the same note for the text actor and the latent actor.

--rows paper (default): the message as the paper defines it (Sec. 3: h_l is the last-layer
    state immediately before predicting note token l): h_1 = h1_layers[question, -1], then
    note_states rows 0..L-2. L rows for an L-token note; row l lines up with note token l.
--rows collector: what the released collector saves: note_states rows 0..L-1 (the state at
    token l, i.e. the paper's h_2..h_{L+1}); h_1 is not used.

  python /work/ISAC/scripts/bird/export_train.py --run_dir data/bird/collect/full \
      --out data/bird/train/full --split train
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(__file__))
from common import ACTOR_PROMPT, ACTOR_REPLY, message_rows  # noqa: E402

BAD_NOTE = ("has_sql", "has_think", "capped")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train", choices=["train", "dev"])
    ap.add_argument("--rows", default="paper", choices=["paper", "collector"])
    ap.add_argument("--limit", type=int, default=0, help="keep only the first N questions after filtering (tests)")
    ap.add_argument("--keep_bad_gold", action="store_true",
                    help="keep questions whose gold query fails or returns no rows (default: drop them)")
    ap.add_argument("--note", type=int, default=-1,
                    help="note index j to use; -1 = the first note without SQL, thinking or a length cut")
    a = ap.parse_args()

    qs = [json.loads(l) for l in open(os.path.join(a.run_dir, "questions.jsonl"))]
    gold = {}
    for l in open(os.path.join(a.run_dir, "gold.jsonl")):
        g = json.loads(l)
        gold[g["qid"]] = g
    notes = {}
    ndir = os.path.join(a.run_dir, "notes")
    for fn in sorted(os.listdir(ndir)):
        if fn.endswith(".jsonl"):
            for l in open(os.path.join(ndir, fn)):
                n = json.loads(l)
                notes.setdefault(n["qid"], {})[n["j"]] = n
    # where every question and note sits in the state shards
    sdir = os.path.join(a.run_dir, "states")
    q_at, n_at = {}, {}
    for fn in sorted(os.listdir(sdir)):
        if fn.endswith(".json"):
            idx = json.load(open(os.path.join(sdir, fn)))
            shard = os.path.join(sdir, fn[:-5] + ".safetensors")
            for pos, qid in enumerate(idx["questions"]):
                q_at[qid] = (shard, pos)
            for e in idx["notes"]:
                n_at[e["id"]] = (shard, e["start"], e["len"])

    dropped = Counter()
    keep = []
    for q in qs:
        if q["split"] != a.split:
            continue
        g = gold[q["qid"]]
        if not a.keep_bad_gold and not g["ok"]:
            dropped["gold query fails"] += 1
            continue
        if not a.keep_bad_gold and g.get("n_rows", 0) == 0:
            dropped["gold returns no rows"] += 1
            continue
        mine = notes[q["qid"]]
        if a.note >= 0:
            pick = mine[a.note]
        else:
            ok = [mine[j] for j in sorted(mine) if not any(mine[j]["flags"][f] for f in BAD_NOTE)]
            if not ok:
                dropped["every note has SQL, thinking or a length cut"] += 1
                continue
            pick = ok[0]
        if pick["n_tokens"] < 2:
            dropped["note shorter than 2 tokens"] += 1
            continue
        keep.append((q, pick))
    if a.limit:
        keep = keep[: a.limit]
    print(f"[export] {a.split}: keeping {len(keep)} questions; dropped {dict(dropped)}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    items = [{
        "id": q["qid"], "db_id": q["db_id"],
        "conversations": [
            {"from": "human", "value": ACTOR_PROMPT.format(question=q["question"])},
            {"from": "gpt", "value": ACTOR_REPLY.format(sql=q["gold_sql"])},
        ],
    } for q, _ in keep]
    json.dump(items, open(os.path.join(a.out, "data.json"), "w"))

    def rows():
        cur, f = None, None
        for q, n in keep:
            shard, start, length = n_at[n["id"]]
            assert length == n["n_tokens"], (n["id"], length, n["n_tokens"])
            if shard != cur:
                if f is not None:
                    f.__exit__(None, None, None)
                f = safe_open(shard, "np").__enter__()
                cur = shard
            qshard, qpos = q_at[q["qid"]]
            assert qshard == shard
            h = message_rows(f, qpos, start, length, a.rows)
            assert h.shape == (length, 2560) and np.isfinite(h).all(), (n["id"], h.shape)
            yield {"task": q["question"], "task_id": q["qid"], "plan": n["text"], "hidden_state": h}
        if f is not None:
            f.__exit__(None, None, None)

    # hidden/data.parquet with the released schema (hidden_state = list<list<float>>), written in
    # row groups of 64 questions so memory stays small.
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = pa.schema([("task", pa.string()), ("task_id", pa.string()), ("plan", pa.string()),
                        ("hidden_state", pa.list_(pa.list_(pa.float32())))])
    os.makedirs(os.path.join(a.out, "hidden"), exist_ok=True)
    path = os.path.join(a.out, "hidden", "data.parquet")
    t0 = time.time()

    def flush(writer, batch):
        lens = [r["hidden_state"].shape[0] for r in batch]
        values = pa.array(np.concatenate([r["hidden_state"].ravel() for r in batch]), pa.float32())
        inner = pa.ListArray.from_arrays(pa.array(np.arange(sum(lens) + 1, dtype=np.int32) * 2560), values)
        outer = pa.ListArray.from_arrays(pa.array(np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)), inner)
        writer.write_table(pa.table({"task": [r["task"] for r in batch], "task_id": [r["task_id"] for r in batch],
                                     "plan": [r["plan"] for r in batch], "hidden_state": outer}, schema=schema))

    with pq.ParquetWriter(path + ".tmp", schema, compression="zstd") as writer:
        batch = []
        for r in rows():
            batch.append(r)
            if len(batch) == 64:
                flush(writer, batch)
                batch = []
        if batch:
            flush(writer, batch)
    os.replace(path + ".tmp", path)
    n_rows = sum(n["n_tokens"] for _, n in keep)
    meta = {
        "source_run": a.run_dir, "split": a.split, "rows": a.rows, "questions": len(keep),
        "dropped": dict(dropped), "limit": a.limit, "keep_bad_gold": a.keep_bad_gold, "note": a.note,
        "notes_used_by_j": dict(Counter(n["j"] for _, n in keep)),
        "state_rows": n_rows, "mean_note_tokens": round(n_rows / max(1, len(keep)), 1),
        "max_note_tokens": max(n["n_tokens"] for _, n in keep),
        "actor_prompt": ACTOR_PROMPT, "actor_reply": ACTOR_REPLY,
    }
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"[export] wrote {len(keep)} items, {n_rows} state rows in {time.time() - t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
