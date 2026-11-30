#!/usr/bin/env python
"""Run every gold SQL query once (CPU only, parallel) so broken or very slow gold
labels can be dropped before training. Writes <run_dir>/gold.jsonl:
qid, ok, error, n_rows, result_hash (sha1 of the sorted result set), seconds.

  python /work/ISAC/scripts/bird/gold_check.py --run_dir data/bird/collect/full
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(__file__))
from common import result_hash, run_sql  # noqa: E402


def check(q):
    t0 = time.time()
    res, err = run_sql(q["db_path"], q["gold_sql"], timeout=60.0)
    out = {"qid": q["qid"], "ok": err is None, "error": err, "seconds": round(time.time() - t0, 3)}
    if res is not None:
        out["n_rows"] = len(res)
        out["result_hash"] = result_hash(res)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    out = os.path.join(a.run_dir, "gold.jsonl")
    if os.path.exists(out):
        print(f"[gold] {out} exists, keeping it")
        return
    qs = [json.loads(l) for l in open(os.path.join(a.run_dir, "questions.jsonl"))]
    t0 = time.time()
    with Pool(a.workers) as pool, open(out + ".tmp", "w") as f:
        rows = []
        for r in pool.imap(check, qs, chunksize=4):
            f.write(json.dumps(r) + "\n")
            rows.append(r)
    os.replace(out + ".tmp", out)
    bad = [r for r in rows if not r["ok"]]
    empty = sum(1 for r in rows if r.get("n_rows") == 0)
    print(f"[gold] {len(rows)} queries in {time.time() - t0:.0f}s: {len(bad)} fail, {empty} return no rows", flush=True)


if __name__ == "__main__":
    main()
