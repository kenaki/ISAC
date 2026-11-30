#!/usr/bin/env python
"""Stage 3 of the BIRD collection: sender hidden states for every note (HF, teacher forcing).

Runs after notes_vllm.py. For each question the prompt is run once and all its
notes run on top of the cached prompt (common.question_states; checked equal to a
plain forward by check_precision.py). Writes shards of `--shard` questions:
  states/shard_NNNNN.safetensors
    note_states  [rows, 2560]  last-layer state at each note token (Interlat's rows)
    note_entropy [rows]        next-token entropy at each row (nats)
    h1_layers    [Q, 37, 2560] every hidden_states entry at the last prompt position (last = h_1)
    h1_entropy   [Q]           first-token entropy
  states/shard_NNNNN.json      index: questions in order; per note id -> start, length
Finished shards are skipped, so the stage resumes after a crash.

  python /work/ISAC/scripts/bird/states_hf.py --run_dir data/bird/collect/full
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from common import common_prefix_len, entropies, prompt_cache, question_states  # noqa: E402

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--shard", type=int, default=128, help="questions per shard")
    ap.add_argument("--out", default="states", help="output folder under run_dir")
    ap.add_argument("--no_reuse_prefix", dest="reuse_prefix", action="store_false")
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (tests)")
    a = ap.parse_args()

    cfg = json.load(open(os.path.join(a.run_dir, "config.json")))
    dtype = DTYPES[cfg["states"]["dtype"]]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    qs = [json.loads(l) for l in open(os.path.join(a.run_dir, "questions.jsonl"))]
    if a.limit:
        qs = qs[: a.limit]
    notes = defaultdict(list)
    ndir = os.path.join(a.run_dir, "notes")
    for fn in sorted(os.listdir(ndir)):
        if fn.endswith(".jsonl"):
            for l in open(os.path.join(ndir, fn)):
                n = json.loads(l)
                notes[n["qid"]].append(n)
    missing = [q["qid"] for q in qs if len(notes[q["qid"]]) != cfg["sampling"]["k"]]
    if missing:
        sys.exit(f"[states] {len(missing)} questions lack notes (first: {missing[:3]}); run notes_vllm.py first")

    sdir = os.path.join(a.run_dir, a.out)
    os.makedirs(sdir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=dtype, device_map="cuda").eval()

    # Every prompt of one database starts with the same instruction + schema. Its KV
    # cache is computed once per run of consecutive same-database questions and copied
    # for each question (questions.jsonl is grouped by database).
    pids = {q["qid"]: tok(q["prompt"])["input_ids"] for q in qs}
    by_db = defaultdict(list)
    for q in qs:
        by_db[q["db_id"]].append(pids[q["qid"]])
    plen = {db: min(common_prefix_len(v), min(len(x) for x in v) - 1) for db, v in by_db.items()}
    shared = sum(plen[q["db_id"]] for q in qs) / sum(len(v) for v in pids.values())
    print(f"[states] shared database prefix = {shared:.0%} of prompt tokens", flush=True)
    cur = {"db": None, "cache": None}

    def prefix_for(q):
        if cur["db"] != q["db_id"]:
            cur["cache"] = None
            torch.cuda.empty_cache()
            cur["cache"], _ = prompt_cache(model, pids[q["qid"]][:plen[q["db_id"]]])
            cur["db"] = q["db_id"]
        return plen[q["db_id"]], cur["cache"]

    n_shards = (len(qs) + a.shard - 1) // a.shard
    todo = [s for s in range(n_shards) if not os.path.exists(os.path.join(sdir, f"shard_{s:05d}.json"))]
    print(f"[states] {len(qs)} questions, {n_shards} shards, {len(todo)} to do, dtype {dtype}", flush=True)
    t_start = time.time()
    for done, s in enumerate(todo, 1):
        chunk = qs[s * a.shard:(s + 1) * a.shard]
        rows, ents, h1s, h1e, index = [], [], [], [], {"questions": [], "notes": []}
        start = 0
        for q in chunk:
            ns = sorted(notes[q["qid"]], key=lambda n: n["j"])
            h1l, st = question_states(model, pids[q["qid"]], [n["token_ids"] for n in ns], tok.pad_token_id,
                                      prefix=prefix_for(q) if a.reuse_prefix else None)
            h1s.append(h1l.float().cpu())
            h1e.append(entropies(model, h1l[-1:]).cpu())
            for n, x in zip(ns, st):
                rows.append(x.float().cpu())
                ents.append(entropies(model, x).cpu() if x.shape[0] else torch.zeros(0))
                index["notes"].append({"id": n["id"], "qid": q["qid"], "start": start, "len": x.shape[0]})
                start += x.shape[0]
            index["questions"].append(q["qid"])
        tensors = {"note_states": torch.cat(rows).contiguous(), "note_entropy": torch.cat(ents).contiguous(),
                   "h1_layers": torch.stack(h1s).contiguous(), "h1_entropy": torch.cat(h1e).contiguous()}
        base = os.path.join(sdir, f"shard_{s:05d}")
        save_file(tensors, base + ".safetensors.tmp")
        os.replace(base + ".safetensors.tmp", base + ".safetensors")
        json.dump(index, open(base + ".json.tmp", "w"))
        os.replace(base + ".json.tmp", base + ".json")  # the .json marks the shard as finished
        el = time.time() - t_start
        eta = el / done * (len(todo) - done)
        print(f"[states] shard {s + 1}/{n_shards}: {len(chunk)} questions, {start} rows; "
              f"{el / 60:.0f} min elapsed, ETA {eta / 3600:.1f} h", flush=True)
    print("[states] done", flush=True)


if __name__ == "__main__":
    main()
