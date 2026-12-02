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

The schema run (2026-12-02): a second conversation file next to data.json, on the same hidden/ (the trainer
finds a question's message by its id, so a file with fewer questions needs no new parquet):

  python /work/ISAC/scripts/bird/export_train.py --run_dir data/bird/collect/full \
      --out data/bird/train/full --json_only --json_name data_names.json --actor_prompt names \
      --max_tokens 1024 --exclude_qids data/bird/train/full/val_qids.txt --heldout_dbs 5

  --actor_prompt names   the actor's prompt also lists the database's tables and columns (common.py)
  --max_tokens N         drops questions whose training sequence is longer than N tokens (the trainer would
                         cut the gold SQL short); measured with the trainer's own preprocessing
  --exclude_qids FILE    questions left out altogether, kept for scoring (the 439 of the first run's
                         validation split, which the rename test is built on)
  --heldout_dbs N|a,b,c  whole databases for validation: their question ids go to <name>.eval_ids.txt, which
                         pod_train.sh hands to the trainer (EVAL_IDS). The released split (a random 5% of
                         questions) shares its databases with training, so it cannot see schema recall.
"""
import argparse
import json
import os
import sys
import time
import contextlib
import io
import random
from collections import Counter

import numpy as np
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(__file__))
from common import ACTOR_PROMPTS, ACTOR_REPLY, TRAINER_INTRO, actor_prompt, message_rows  # noqa: E402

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
    ap.add_argument("--actor_prompt", default="blind", choices=sorted(ACTOR_PROMPTS),
                    help="blind = question only (the first run); names = plus the database's tables and columns")
    ap.add_argument("--json_name", default="data.json", help="name of the conversation file under --out")
    ap.add_argument("--json_only", action="store_true",
                    help="write only the conversation file; hidden/data.parquet must already hold these questions")
    ap.add_argument("--max_tokens", type=int, default=0,
                    help="drop questions whose training sequence is longer than this (0 = keep all)")
    ap.add_argument("--base_name", default="Qwen/Qwen3-4B-Base", help="the actor's base model (for --max_tokens)")
    ap.add_argument("--exclude_qids", default="", help="file of question ids to leave out (kept for scoring)")
    ap.add_argument("--heldout_dbs", default="",
                    help="whole databases for validation: a number (picked at random among databases with "
                         "40 to 150 kept questions) or a comma list of db ids")
    ap.add_argument("--heldout_seed", type=int, default=42)
    a = ap.parse_args()
    stem = a.json_name[:-5] if a.json_name.endswith(".json") else a.json_name
    meta_name = "meta.json" if a.json_name == "data.json" else stem + ".meta.json"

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
    if a.exclude_qids:
        out_ids = set(open(a.exclude_qids).read().split())
        dropped["left out for scoring (--exclude_qids)"] = sum(q["qid"] in out_ids for q, _ in keep)
        keep = [(q, n) for q, n in keep if q["qid"] not in out_ids]
    if a.limit:
        keep = keep[: a.limit]
    prompts = {q["qid"]: actor_prompt(q, a.actor_prompt) for q, _ in keep}
    lengths = {}
    if a.max_tokens:
        # The length the trainer builds: its chat template, its extra line after the prompt, the gold reply.
        # (The message sits in its own slot of --prepended_length positions and does not count here.)
        import transformers
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "interlat", "core_training"))
        from data_processor import preprocess_with_position_tracking
        tok = transformers.AutoTokenizer.from_pretrained(a.base_name, model_max_length=8192, padding_side="right",
                                                         use_fast=False)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        for q, _ in keep:
            conv = [{"from": "human", "value": prompts[q["qid"]] + TRAINER_INTRO},
                    {"from": "gpt", "value": ACTOR_REPLY.format(sql=q["gold_sql"])}]
            with contextlib.redirect_stdout(io.StringIO()):
                ids = preprocess_with_position_tracking([conv], tok, a.base_name)["input_ids"][0]
            lengths[q["qid"]] = int(ids.ne(tok.pad_token_id).nonzero().max()) + 1
        over = Counter(q["db_id"] for q, _ in keep if lengths[q["qid"]] > a.max_tokens)
        dropped[f"longer than {a.max_tokens} tokens"] = sum(over.values())
        print(f"[export] longer than {a.max_tokens} tokens, by database: {dict(over)}", flush=True)
        keep = [(q, n) for q, n in keep if lengths[q["qid"]] <= a.max_tokens]
    heldout = []
    if a.heldout_dbs:
        per_db = Counter(q["db_id"] for q, _ in keep)
        if a.heldout_dbs.isdigit():
            pool = sorted(d for d, c in per_db.items() if 40 <= c <= 150)
            heldout = sorted(random.Random(a.heldout_seed).sample(pool, int(a.heldout_dbs)))
        else:
            heldout = sorted(x for x in a.heldout_dbs.split(",") if x)
            assert all(d in per_db for d in heldout), [d for d in heldout if d not in per_db]
        print(f"[export] validation databases: { {d: per_db[d] for d in heldout} } "
              f"({sum(per_db[d] for d in heldout)} questions)", flush=True)
    print(f"[export] {a.split}: keeping {len(keep)} questions; dropped {dict(dropped)}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    items = [{
        "id": q["qid"], "db_id": q["db_id"],
        "conversations": [
            {"from": "human", "value": prompts[q["qid"]]},
            {"from": "gpt", "value": ACTOR_REPLY.format(sql=q["gold_sql"])},
        ],
    } for q, _ in keep]
    json.dump(items, open(os.path.join(a.out, a.json_name), "w"))
    eval_ids = [q["qid"] for q, _ in keep if q["db_id"] in heldout]
    if heldout:
        open(os.path.join(a.out, stem + ".eval_ids.txt"), "w").write("\n".join(eval_ids) + "\n")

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
    if a.json_only:  # the parquet stays as it is; every question of the new file must be in it
        have = set(pq.read_table(path, columns=["task_id"]).column("task_id").to_pylist())
        missing = [q["qid"] for q, _ in keep if q["qid"] not in have]
        assert not missing, f"{len(missing)} questions are not in {path}, e.g. {missing[:3]}"

    def flush(writer, batch):
        lens = [r["hidden_state"].shape[0] for r in batch]
        values = pa.array(np.concatenate([r["hidden_state"].ravel() for r in batch]), pa.float32())
        inner = pa.ListArray.from_arrays(pa.array(np.arange(sum(lens) + 1, dtype=np.int32) * 2560), values)
        outer = pa.ListArray.from_arrays(pa.array(np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)), inner)
        writer.write_table(pa.table({"task": [r["task"] for r in batch], "task_id": [r["task_id"] for r in batch],
                                     "plan": [r["plan"] for r in batch], "hidden_state": outer}, schema=schema))

    if not a.json_only:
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
        "actor_prompt_kind": a.actor_prompt, "actor_prompt": ACTOR_PROMPTS[a.actor_prompt],
        "actor_reply": ACTOR_REPLY, "json_name": a.json_name, "json_only": a.json_only,
        "max_tokens": a.max_tokens, "exclude_qids": a.exclude_qids,
        "validation_databases": heldout, "validation_questions": len(eval_ids),
        "training_questions": len(keep) - len(eval_ids),
    }
    if lengths:
        v = sorted(lengths[q["qid"]] for q, _ in keep)
        meta["sequence_tokens"] = {"median": v[len(v) // 2], "p90": v[int(len(v) * 0.9)], "max": v[-1]}
    json.dump(meta, open(os.path.join(a.out, meta_name), "w"), indent=1)
    print(f"[export] wrote {len(keep)} items ({len(eval_ids)} of them validation) to {a.json_name}"
          + ("" if a.json_only else f", {n_rows} state rows") + f" in {time.time() - t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
