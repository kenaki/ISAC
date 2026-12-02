#!/usr/bin/env python
"""Stage 4 of the ALFWorld pipeline: Interlat training files from a finished sender collection.

Writes, under <out>:
  data.json         Interlat `--data_path`, the paper's setup: the expert games of
                    datasets/alfworld_dataset.json with the task text the sender saw
                    (room description + "Your task is to: ...").
  data_nogoal.json  the same games with the goal line removed from the actor's first turn
                    (the hidden-goal setup: the message is the actor's only source of the goal).
  hidden/           Interlat `--hidden_data`: data.parquet with the released columns
                    task, task_id, plan (the plan's text), hidden_state [L, 2560] float32.
                    One file serves both setups: the sender's side is the same.
  meta.json         what was written and the settings

The trainer itself joins turn 0 (instructions) and turn 2 (task) with a line break, appends
"Now, you are given a step-by-step plan to complete this task as follow: " and the message slot
(core_training/data_processor.py), so nothing of that is done here. Every other turn is the expert's
game, unchanged.

One plan per game (--plan, default 0), the same plan for the text actor and the latent actor.
--rows as in scripts/bird/export_train.py: `paper` = h_1 then plan rows 0..L-2 (the state immediately
before each plan token), `collector` = plan rows 0..L-1 (what the released collector saves).

Run from interlat/:
  python /work/ISAC/scripts/alfworld/export_train.py --run_dir data/alfworld/collect/full \
      --out data/alfworld/train/full
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
from safetensors import safe_open

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bird"))
from common import message_rows  # noqa: E402

BAD_PLAN = ("has_think", "capped")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_json", default="datasets/alfworld_dataset.json")
    ap.add_argument("--rows", default="paper", choices=["paper", "collector"])
    ap.add_argument("--plan", type=int, default=0, help="which of the game's plans to train on")
    ap.add_argument("--limit", type=int, default=0, help="first N games only (tests)")
    ap.add_argument("--max_game_tokens", type=int, default=0,
                    help="tests only: keep games whose conversation is at most this many characters / 4")
    a = ap.parse_args()

    qs = {}
    for l in open(os.path.join(a.run_dir, "questions.jsonl")):
        q = json.loads(l)
        if q["split"] == "train":
            qs[q["qid"]] = q
    notes = {}
    ndir = os.path.join(a.run_dir, "notes")
    for fn in sorted(os.listdir(ndir)):
        if fn.endswith(".jsonl"):
            for l in open(os.path.join(ndir, fn)):
                n = json.loads(l)
                if n["j"] == a.plan and n["qid"] in qs:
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

    games = json.load(open(a.train_json))
    keep, dropped = [], {}
    for g in games:
        q, n = qs.get(g["id"]), notes.get(g["id"])
        if q is None or n is None:
            dropped["no plan collected"] = dropped.get("no plan collected", 0) + 1
            continue
        if any(n["flags"][f] for f in BAD_PLAN) or n["n_tokens"] < 2:
            dropped["plan capped, thinking or empty"] = dropped.get("plan capped, thinking or empty", 0) + 1
            continue
        c = g["conversations"]
        # the layout the trainer expects: instructions, "OK", task, then the game
        assert c[0]["from"] == "human" and c[1]["from"] == "gpt" and c[2]["from"] == "human" and len(c) > 3, g["id"]
        assert c[2]["value"] == q["task_raw"], g["id"]
        if a.max_game_tokens and sum(len(t["value"]) for t in c) / 4 > a.max_game_tokens:
            continue
        keep.append((g, q, n))
    if a.limit:
        keep = keep[: a.limit]
    print(f"[export] keeping {len(keep)} of {len(games)} games; dropped {dropped}", flush=True)

    os.makedirs(a.out, exist_ok=True)

    def items(field):
        out = []
        for g, q, _ in keep:
            c = copy.deepcopy(g["conversations"])
            c[2]["value"] = q[field]
            out.append({"id": g["id"], "game_file": g.get("game_file"), "conversations": c})
        return out

    json.dump(items("task"), open(os.path.join(a.out, "data.json"), "w"))
    nogoal = items("room")
    assert not any("Your task is to" in t["value"] for it in nogoal for t in it["conversations"] if t["from"] == "human")
    json.dump(nogoal, open(os.path.join(a.out, "data_nogoal.json"), "w"))

    def rows():
        cur, f = None, None
        for g, q, n in keep:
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
            yield {"task": q["task"], "task_id": q["qid"], "plan": n["text"], "hidden_state": h}
        if f is not None:
            f.__exit__(None, None, None)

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
            if len(batch) == 32:
                flush(writer, batch)
                batch = []
        if batch:
            flush(writer, batch)
    os.replace(path + ".tmp", path)
    lens = [n["n_tokens"] for _, _, n in keep]
    meta = {
        "source_run": a.run_dir, "rows": a.rows, "plan": a.plan, "games": len(keep), "dropped": dropped,
        "limit": a.limit, "state_rows": sum(lens), "median_plan_tokens": sorted(lens)[len(lens) // 2],
        "max_plan_tokens": max(lens),
        "files": {"data.json": "actor sees the task line (the paper's setup)",
                  "data_nogoal.json": "the task line is removed from the actor's first turn"},
    }
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"[export] wrote {len(keep)} games, {sum(lens)} state rows in {time.time() - t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
