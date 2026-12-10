#!/usr/bin/env python
"""Stage 5 of the ALFWorld pipeline: the test games' messages in the format the rollout loader reads.

The rollout harness (interlat/eval/alfworld/eval_agent/main.py, HiddenStateLoader) loads a folder with
datasets.load_dataset and reads the released columns task, task_id, plan, hidden_state:
  <out>/test.parquet        the 140 seen games    (main.py --split dev)
  <out>/validation.parquet  the 134 unseen games  (main.py --split test)
  <out>/meta.json           what was written and the settings

One plan per game (--plan, default 0) and the message rows of the training export (--rows paper =
h_1 then plan rows 0..L-2), so a test game's message is built exactly as a training game's was. `plan`
is the plan's text (the text arm), `hidden_state` its vectors [L, 2560] float32 (the latent arm).

The loader finds a game's message by its task text (room description + "Your task is to: ..."), not by
an id. Several test games share one task text (the same room and goal with the objects placed
differently): 139 distinct texts in the 140 seen games, 78 in the 134 unseen games. The sender saw the
same prompt for all of them, and the loader keeps the last row of each text, so games with the same
text play with the same message. meta.json lists the row each text resolves to.

Run from interlat/:
  python /work/ISAC/scripts/alfworld/export_rollout.py --run_dir data/alfworld/collect/full \
      --out data/alfworld/rollout/full

The 790 games nobody has played (blind_games.py) are exported in their chunks, one folder per chunk, each
with a validation.parquet (the file the loader reads for any set that is not `dev`):
  python /work/ISAC/scripts/alfworld/export_rollout.py --run_dir data/alfworld/collect/blind \
      --out data/alfworld/rollout/blind --blind /work/ISAC/results/alfworld-4b-gate/blind_games.csv
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
from safetensors import safe_open

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bird"))
from common import message_rows  # noqa: E402

BAD_PLAN = ("has_think", "capped")
FILES = {"seen": "test.parquet", "unseen": "validation.parquet"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="paper", choices=["paper", "collector"], help="must match the training export")
    ap.add_argument("--plan", type=int, default=0, help="which of the game's plans is the message")
    ap.add_argument("--blind", default="", help="blind_games.csv: export its chunks (blind0, ...) instead of seen and unseen")
    a = ap.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq

    qs = [json.loads(l) for l in open(os.path.join(a.run_dir, "questions.jsonl"))]
    notes = {}
    ndir = os.path.join(a.run_dir, "notes")
    for fn in sorted(os.listdir(ndir)):
        if fn.endswith(".jsonl"):
            for l in open(os.path.join(ndir, fn)):
                n = json.loads(l)
                if n["j"] == a.plan:
                    notes[n["qid"]] = n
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

    schema = pa.schema([("task", pa.string()), ("task_id", pa.string()), ("plan", pa.string()),
                        ("hidden_state", pa.list_(pa.list_(pa.float32())))])
    os.makedirs(a.out, exist_ok=True)
    meta = {"source_run": a.run_dir, "rows": a.rows, "plan": a.plan, "splits": {}}
    t0 = time.time()
    if a.blind:
        chunk = {r["qid"]: "blind" + r["chunk"] for r in csv.DictReader(open(a.blind))}
        assert set(chunk) == {q["qid"] for q in qs}, f"{a.run_dir} does not hold exactly the games of {a.blind}"
        sets = [(c, os.path.join(c, "validation.parquet"), [q for q in qs if chunk[q["qid"]] == c])
                for c in sorted(set(chunk.values()))]
    else:
        sets = [(split, fname, [q for q in qs if q["split"] == split]) for split, fname in FILES.items()]
    for split, fname, games in sets:
        assert games, f"no {split} games in {a.run_dir}"
        handles, batch, lens = {}, [], []
        for q in games:
            n = notes[q["qid"]]
            assert not any(n["flags"][f] for f in BAD_PLAN) and n["n_tokens"] >= 2, n["id"]
            # the rollout's task text has one line break before the task line, and so has the collection
            assert q["task"] == q["room"] + "\nYour task is to: " + q["goal"] and "\n\n" not in q["task"], q["qid"]
            shard, start, length = n_at[n["id"]]
            assert length == n["n_tokens"] and q_at[q["qid"]][0] == shard, n["id"]
            if shard not in handles:
                handles[shard] = safe_open(shard, "np").__enter__()
            h = message_rows(handles[shard], q_at[q["qid"]][1], start, length, a.rows)
            assert h.shape == (length, 2560) and np.isfinite(h).all(), (n["id"], h.shape)
            batch.append({"task": q["task"], "task_id": q["qid"], "plan": n["text"], "hidden_state": h})
            lens.append(length)
        for f in handles.values():
            f.__exit__(None, None, None)
        values = pa.array(np.concatenate([r["hidden_state"].ravel() for r in batch]), pa.float32())
        inner = pa.ListArray.from_arrays(pa.array(np.arange(sum(lens) + 1, dtype=np.int32) * 2560), values)
        outer = pa.ListArray.from_arrays(pa.array(np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)), inner)
        path = os.path.join(a.out, fname)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pq.write_table(pa.table({"task": [r["task"] for r in batch], "task_id": [r["task_id"] for r in batch],
                                 "plan": [r["plan"] for r in batch], "hidden_state": outer}, schema=schema),
                       path + ".tmp", compression="zstd", row_group_size=16)
        os.replace(path + ".tmp", path)
        used = {}
        for r in batch:  # the loader keeps the last row of each task text
            used[r["task"]] = r["task_id"]
        meta["splits"][split] = {
            "file": fname, "games": len(batch), "distinct_task_texts": len(used),
            "distinct_goals": len({q["goal"] for q in games}), "state_rows": int(sum(lens)),
            "median_plan_tokens": int(sorted(lens)[len(lens) // 2]), "max_plan_tokens": int(max(lens)),
            "message_used": {q["qid"]: used[q["task"]] for q in games if used[q["task"]] != q["qid"]},
        }
        print(f"[export] {split}: {len(batch)} games, {len(used)} distinct task texts, {sum(lens)} rows -> {path}",
              flush=True)
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"[export] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
