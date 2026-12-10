#!/usr/bin/env python
"""Stage 1 of the ALFWorld sender collection (Qwen3-4B): one row per game with its sender prompt.

The sender sees the room description and the task and writes a plan, with the released collector's
prompt word for word (interlat/data_collection/alfworld_collection.py, ALFWORLD_TEMPLATE). The rows
have the fields the BIRD stages read, so stages 2 and 3 are scripts/bird/notes_vllm.py and
states_hf.py unchanged: k plans per game, then the sender's states over each plan by teacher forcing.

Games:
  train   3,119  interlat/datasets/alfworld_dataset.json (ETO expert games; task = conversations[2])
  seen      140  the rollout test games in rooms seen in training
  unseen    134  the rollout test games in new rooms
  any other name  the rows of --tasks_file with that split: the 790 games nobody has played
                  (scripts/alfworld/blind_games.py; splits validation, left_out_train, valid_train)

Nothing here depends on whether the actor will see the task line: `room` and `goal` are stored apart so
the actor's side can drop the goal later (the hidden-goal setup).

Writes <run_dir>/questions.jsonl and <run_dir>/config.json. Run from interlat/:
  python /work/ISAC/scripts/alfworld/prep.py --run_dir data/alfworld/collect/full
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bird"))
from common import chat  # noqa: E402

# The released collector's prompt, including its line breaks and indentation.
ALFWORLD_TEMPLATE = '''
    Please provide a general plan to solve this task.\n

    The task is: {task}
    '''
ARCHIVE = "/work/ISAC/_archive/2026-11-30/interlat/data"
TASK_LINE = re.compile(r"\n+Your task is to: ")


def load_games(split, train_json, tasks_file=""):
    """(task_id, task text) pairs in file order."""
    if split == "train":
        return [(g["id"], g["conversations"][2]["value"]) for g in json.load(open(train_json))]
    if split not in ("seen", "unseen"):
        rows = [json.loads(l) for l in open(tasks_file)]
        return [(r["qid"], r["task"]) for r in rows if r["split"] == split]
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(ARCHIVE, f"alfworld_eval_{split}", "data.parquet"), columns=["task", "task_id"])
    return [(r["task_id"], r["task"]) for r in t.to_pylist()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--train_json", default="datasets/alfworld_dataset.json")
    ap.add_argument("--splits", nargs="+", default=["seen", "unseen", "train"])
    ap.add_argument("--tasks_file", default="data/alfworld/blind/tasks.jsonl",
                    help="games of any split other than seen, unseen and train: jsonl rows with qid, split, task")
    ap.add_argument("--limit", type=int, default=0, help="first N games per split (tests)")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--k", type=int, default=4, help="plans per game")
    ap.add_argument("--max_new", type=int, default=1024, help="plan token cap; 1024 = the actor's slot in our ALFWorld runs")
    ap.add_argument("--top_k", type=int, default=50, help="released collector default")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--state_dtype", default="float32")
    ap.add_argument("--task_newlines", default="single", choices=["single", "keep"],
                    help="the training file has a blank line before 'Your task is to:' and the test games do not; "
                         "single = one line break for every game, so the sender's prompt has one format")
    a = ap.parse_args()
    os.makedirs(a.run_dir, exist_ok=True)
    out_q = os.path.join(a.run_dir, "questions.jsonl")
    if os.path.exists(out_q):
        print(f"{out_q} exists, keeping it")
        return

    tok = AutoTokenizer.from_pretrained(a.model)
    rows = []
    for split in a.splits:
        games = load_games(split, a.train_json, a.tasks_file)
        assert games, f"no games for split {split}"
        if a.limit:
            games = games[: a.limit]
        for i, (tid, raw) in enumerate(games):
            parts = TASK_LINE.split(raw)
            assert len(parts) == 2, (tid, raw[-120:])
            room, goal = parts[0], parts[1].strip()
            task = room + "\nYour task is to: " + goal if a.task_newlines == "single" else raw
            prompt = chat(tok, ALFWORLD_TEMPLATE.format(task=task))
            rows.append({
                "qid": tid, "split": split, "idx": i, "db_id": split,  # db_id: the state stage groups by it
                "task_raw": raw, "task": task, "room": room, "goal": goal,
                "prompt": prompt, "prompt_tokens": len(tok(prompt)["input_ids"]),
            })
        print(f"{split}: {len(games)} games, {len({r['goal'] for r in rows if r['split'] == split})} distinct goals",
              flush=True)
    assert len({r["qid"] for r in rows}) == len(rows), "game ids repeat"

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
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "isac_commit": commit, "bench": "alfworld",
        "model": a.model, "prompt_version": "released", "prompt_template": ALFWORLD_TEMPLATE, "thinking": False,
        "task_newlines": a.task_newlines, "splits": a.splits, "limit": a.limit, "n_questions": len(rows),
        "sampling": {"k": a.k, "temperature": 0.7, "top_p": 0.9, "top_k": a.top_k, "max_new_tokens": a.max_new,
                     "seed": a.seed, "retry_flags": ["has_think", "capped"], "retries": 2},
        "states": {"dtype": a.state_dtype, "tf32": False, "rows": "last-layer state at each plan token "
                   "(Interlat's rows; closing <|im_end|> excluded)", "h1_layers": "all hidden_states entries "
                   "at the last prompt position; last entry = h_1"},
        "prompt_tokens": {"min": pt[0], "median": pt[len(pt) // 2], "max": pt[-1]},
    }
    json.dump(cfg, open(os.path.join(a.run_dir, "config.json"), "w"), indent=2)
    print(f"wrote {len(rows)} games; prompt tokens median {pt[len(pt) // 2]} max {pt[-1]}")


if __name__ == "__main__":
    main()
