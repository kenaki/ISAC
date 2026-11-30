#!/usr/bin/env python
"""Stage 1 of the BIRD collection: one row per question with its sender prompt.

Writes <run_dir>/questions.jsonl (dev first, then train) and <run_dir>/config.json.
The collection does not depend on how questions are later split into
actor-train / gate-train / test: that is decided afterwards from db_id.

  python /work/ISAC/scripts/bird/prep.py --run_dir data/bird/collect/full
"""
import argparse
import json
import os
import subprocess
import sys
import time

from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from common import PROMPTS, chat, schema_text  # noqa: E402

SPLITS = {  # split -> (folder under raw/, questions file, databases folder)
    "dev": ("dev_20240627", "dev.json", "dev_databases"),
    "train": ("train", "train.json", "train_databases"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--raw", default="data/bird/raw")
    ap.add_argument("--splits", nargs="+", default=["dev", "train"])
    ap.add_argument("--limit", type=int, default=0, help="first N questions per split (tests)")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--prompt", default="v2", choices=sorted(PROMPTS))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max_new", type=int, default=320)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--state_dtype", default="float32")
    a = ap.parse_args()
    os.makedirs(a.run_dir, exist_ok=True)
    out_q = os.path.join(a.run_dir, "questions.jsonl")
    if os.path.exists(out_q):
        print(f"{out_q} exists, keeping it")
        return

    tok = AutoTokenizer.from_pretrained(a.model)
    template = PROMPTS[a.prompt]
    rows, schemas = [], {}
    for split in a.splits:
        folder, qfile, dbdir = SPLITS[split]
        data = json.load(open(os.path.join(a.raw, folder, qfile)))
        if a.limit:
            data = data[: a.limit]
        for i, ex in enumerate(data):
            db = os.path.join(a.raw, folder, dbdir, ex["db_id"], ex["db_id"] + ".sqlite")
            if db not in schemas:
                schemas[db] = schema_text(db)
            prompt = chat(tok, template.format(schema=schemas[db], evidence=ex.get("evidence", ""),
                                               question=ex["question"]))
            rows.append({
                "qid": f"{split}-{ex.get('question_id', i)}", "split": split, "idx": i,
                "db_id": ex["db_id"], "db_path": db, "difficulty": ex.get("difficulty"),
                "question": ex["question"], "evidence": ex.get("evidence", ""), "gold_sql": ex["SQL"],
                "prompt": prompt, "prompt_tokens": len(tok(prompt)["input_ids"]),
            })
        print(f"{split}: {len(data)} questions, {len({r['db_id'] for r in rows if r['split'] == split})} databases",
              flush=True)

    with open(out_q + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(out_q + ".tmp", out_q)

    try:
        commit = subprocess.run(["git", "-C", "/work/ISAC", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    pt = sorted(r["prompt_tokens"] for r in rows)
    cfg = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "isac_commit": commit,
        "model": a.model, "prompt_version": a.prompt, "prompt_template": template, "thinking": False,
        "splits": a.splits, "limit": a.limit, "n_questions": len(rows),
        "sampling": {"k": a.k, "temperature": 0.7, "top_p": 0.9, "top_k": None, "max_new_tokens": a.max_new,
                     "seed": a.seed, "retry_flags": ["has_sql", "has_think", "capped"], "retries": 2},
        "states": {"dtype": a.state_dtype, "tf32": False, "rows": "last-layer state at each note token "
                   "(Interlat's rows; closing <|im_end|> excluded)", "h1_layers": "all hidden_states entries "
                   "at the last prompt position; last entry = h_1"},
        "prompt_tokens": {"min": pt[0], "median": pt[len(pt) // 2], "max": pt[-1]},
    }
    json.dump(cfg, open(os.path.join(a.run_dir, "config.json"), "w"), indent=2)
    print(f"wrote {len(rows)} questions; prompt tokens median {pt[len(pt)//2]} max {pt[-1]}")


if __name__ == "__main__":
    main()
