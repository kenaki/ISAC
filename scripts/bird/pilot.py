#!/usr/bin/env python
"""BIRD pilot for the switch gate: Qwen3-4B as sender and as actor, no training.

Split: the sender sees schema + evidence + question; the actor sees the question
and whatever the sender passes on. Three actor arms, scored by execution
(BIRD metric: set of result rows equals the gold set):
  none : question only                       (lower bound, message is needed)
  text : question + sender's text note       (the text channel)
  full : schema + evidence + question        (ceiling, nothing lost in transit)

Also writes one Interlat-format training record for the first example:
conversations (actor turn + gold SQL), plan (= sender note), and the sender's
last-layer hidden states over the note tokens (T x 2560), plus the
last-prompt-token state (a gate feature).

Run in the container:
  python /work/ISAC/scripts/bird/pilot.py --bird_dir data/bird/raw/dev_20240627 --n 24
"""
import argparse
import json
import os
import random
import re
import sqlite3
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SENDER = (
    "You are the database expert on a two-person team. Your teammate must write one "
    "SQLite query that answers the question below, but they cannot see the database. "
    "Write them a short note with everything they need: the tables and exact column "
    "names to use (quote names that contain spaces with backticks), how the tables join, "
    "value formats and codes, and what the hint means in terms of columns. "
    "Do not write the SQL query itself. Keep it under 150 words.\n\n"
    "Database schema:\n{schema}\n\nHint: {evidence}\n\nQuestion: {question}"
)
ACTOR_HEAD = "Write one SQLite query that answers the question. Reply with only the query in a ```sql block."
ACTOR_NONE = ACTOR_HEAD + "\n\nQuestion: {question}"
ACTOR_TEXT = ACTOR_HEAD + "\n\nQuestion: {question}\n\nA teammate who can see the database sent you this note:\n{message}"
ACTOR_FULL = ACTOR_HEAD + "\n\nDatabase schema:\n{schema}\n\nHint: {evidence}\n\nQuestion: {question}"


def schema_text(db_path, n_rows=3):
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = con.cursor()
    out = []
    tables = cur.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    for name, sql in tables:
        out.append(sql.strip() + ";")
        try:
            rows = cur.execute(f'SELECT * FROM "{name}" LIMIT {n_rows}').fetchall()
            cols = [d[0] for d in cur.description]
            body = "\n".join("\t".join(str(v)[:40] for v in r) for r in rows)
            out.append(f"/* {n_rows} example rows from {name}:\n" + "\t".join(cols) + "\n" + body + "\n*/")
        except sqlite3.Error:
            pass
    con.close()
    return "\n\n".join(out)


def run_sql(db_path, sql, timeout=30.0):
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    deadline = time.time() + timeout
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10000)
    try:
        return con.execute(sql).fetchall(), None
    except Exception as e:  # sqlite errors, interrupts, bad SQL
        return None, str(e)[:200]
    finally:
        con.close()


def extract_sql(text):
    blocks = re.findall(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    return (blocks[-1] if blocks else text).strip()


def chat(tok, user):
    return tok.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )


@torch.no_grad()
def generate(model, tok, prompts, max_new, bs):
    outs = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             temperature=None, top_p=None, top_k=None)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


@torch.no_grad()
def sender_states(model, tok, prompt, message):
    """Teacher-force prompt + note; return last-layer states at the note tokens
    (row j = state with note token j as input, as the Interlat collector stores)
    and the last-prompt-token state."""
    p_ids = tok(prompt, return_tensors="pt")["input_ids"]
    m_ids = tok(message, add_special_tokens=False, return_tensors="pt")["input_ids"]
    ids = torch.cat([p_ids, m_ids], 1).to(model.device)
    h = model(ids, output_hidden_states=True).hidden_states[-1][0]
    P = p_ids.shape[1]
    return h[P:].float().cpu(), h[P - 1].float().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bird_dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", default="data/bird/pilot")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    dev = json.load(open(os.path.join(a.bird_dir, "dev.json")))
    db_root = os.path.join(a.bird_dir, "dev_databases")
    rng = random.Random(a.seed)
    by_level = {}
    for ex in dev:
        by_level.setdefault(ex["difficulty"], []).append(ex)
    per = a.n // len(by_level)
    picks = [ex for lvl in sorted(by_level) for ex in rng.sample(by_level[lvl], per)]

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()

    schemas, dbs = {}, []
    for ex in picks:
        db = os.path.join(db_root, ex["db_id"], ex["db_id"] + ".sqlite")
        dbs.append(db)
        if db not in schemas:
            schemas[db] = schema_text(db)

    t0 = time.time()
    s_prompts = [chat(tok, SENDER.format(schema=schemas[d], evidence=ex["evidence"], question=ex["question"]))
                 for ex, d in zip(picks, dbs)]
    notes = generate(model, tok, s_prompts, 300, a.bs)
    t_send = time.time() - t0

    arms = {
        "none": [ACTOR_NONE.format(question=ex["question"]) for ex in picks],
        "text": [ACTOR_TEXT.format(question=ex["question"], message=m) for ex, m in zip(picks, notes)],
        "full": [ACTOR_FULL.format(schema=schemas[d], evidence=ex["evidence"], question=ex["question"])
                 for ex, d in zip(picks, dbs)],
    }
    preds = {k: generate(model, tok, [chat(tok, p) for p in v], 256, a.bs) for k, v in arms.items()}
    t_all = time.time() - t0

    rows = []
    for i, (ex, d) in enumerate(zip(picks, dbs)):
        gold, gerr = run_sql(d, ex["SQL"])
        r = {"question_id": ex["question_id"], "db_id": ex["db_id"], "difficulty": ex["difficulty"],
             "question": ex["question"], "evidence": ex["evidence"], "gold_sql": ex["SQL"],
             "note": notes[i], "note_tokens": len(tok(notes[i], add_special_tokens=False)["input_ids"]),
             "note_has_sql": bool(re.search(r"\bSELECT\b", notes[i], re.I)),
             "schema_tokens": len(tok(schemas[d])["input_ids"]), "gold_error": gerr}
        for k in arms:
            sql = extract_sql(preds[k][i])
            res, err = run_sql(d, sql)
            r[f"{k}_sql"], r[f"{k}_error"] = sql, err
            r[f"{k}_ok"] = gold is not None and res is not None and set(res) == set(gold)
        rows.append(r)

    with open(os.path.join(a.out, "pilot_rows.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # One Interlat-format training record (what the collector + trainer would see).
    ex, d = picks[0], dbs[0]
    states, last_prompt = sender_states(model, tok, s_prompts[0], notes[0])
    record = {
        "id": f"bird-dev-{ex['question_id']}",
        "db_id": ex["db_id"], "difficulty": ex["difficulty"],
        "conversations": [
            {"from": "human", "value": ACTOR_NONE.format(question=ex["question"])},
            {"from": "gpt", "value": "```sql\n" + ex["SQL"] + "\n```"},
        ],
        "plan": notes[0],
        "hidden_state_file": "record_example_states.pt",
        "hidden_state_shape": list(states.shape),
    }
    json.dump(record, open(os.path.join(a.out, "record_example.json"), "w"), indent=2)
    torch.save({"hidden_state": states.to(torch.bfloat16), "last_prompt_state": last_prompt.to(torch.bfloat16)},
               os.path.join(a.out, "record_example_states.pt"))

    print(f"examples {len(rows)}  sender {t_send:.0f}s  total gen {t_all:.0f}s  "
          f"note tokens mean {sum(r['note_tokens'] for r in rows)/len(rows):.0f}  "
          f"schema tokens mean {sum(r['schema_tokens'] for r in rows)/len(rows):.0f}  "
          f"notes with SELECT {sum(r['note_has_sql'] for r in rows)}")
    for lvl in sorted(by_level) + ["all"]:
        sub = [r for r in rows if lvl == "all" or r["difficulty"] == lvl]
        print(f"{lvl:12s} n={len(sub):3d}  " + "  ".join(
            f"{k} {sum(r[f'{k}_ok'] for r in sub)}/{len(sub)}" for k in arms))
    print("record:", record["id"], "states", record["hidden_state_shape"])


if __name__ == "__main__":
    main()
