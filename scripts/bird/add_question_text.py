"""Add question and evidence text to the BIRD label table.

Text source: Hugging Face dataset xu3kev/BIRD-SQL-data-train (9,428 BIRD train questions), read as
JSON pages from the dataset viewer API (offset=o, length<=100; pages that are too large need length=20):
    https://datasets-server.huggingface.co/rows?dataset=xu3kev/BIRD-SQL-data-train&config=default&split=train&offset=o&length=100
That copy is in a different order from the original train.json our qids index, so a question is found
by content instead: same db_id, same number of question words and same hint length (evidence characters).
When that still leaves several different texts, the recorded prompt_tokens decides: the prompt is the same
for every question of a database apart from its hint and question, so (prompt_tokens - tokens of the prompt
built without the schema) is one constant per database, learned from the questions that matched uniquely.
Questions still not pinned to one text are dropped.

usage: /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 scripts/bird/add_question_text.py PAGES_DIR
(PAGES_DIR = folder of the downloaded *.json pages; needs transformers and the Qwen/Qwen3-4B tokenizer)
Writes results/bird-4b-gate/label_table_val_text.csv (label_table_val.csv + question, evidence).
"""
import csv, glob, json, sys
from collections import defaultdict

from transformers import AutoTokenizer

sys.path.insert(0, "scripts/bird")
from common import PROMPTS, chat  # noqa: E402

DIR = "results/bird-4b-gate/"

by_content = defaultdict(set)
for path in glob.glob(sys.argv[1] + "/*.json"):
    for r in json.load(open(path))["rows"]:
        q = r["row"]
        by_content[q["db_id"], len(q["question"].split()), len(q["evidence"])].add((q["question"], q["evidence"]))

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")


def tokens(question, evidence):
    """Prompt tokens without the schema (the schema is the same for the whole database)."""
    prompt = chat(tok, PROMPTS["v2"].format(schema="", evidence=evidence, question=question))
    return len(tok(prompt)["input_ids"])


table = list(csv.DictReader(open(DIR + "label_table_val.csv")))
found = [by_content[t["db_id"], int(t["question_words"]), int(t["hint_chars"])] for t in table]
offset = {}  # db_id -> prompt_tokens minus tokens(), from the questions that matched uniquely
for t, f in zip(table, found):
    if len(f) == 1:
        offset[t["db_id"]] = int(t["prompt_tokens"]) - tokens(*next(iter(f)))

kept = []
for t, f in zip(table, found):
    if len(f) > 1 and t["db_id"] in offset:
        f = {c for c in f if tokens(*c) + offset[t["db_id"]] == int(t["prompt_tokens"])}
    if len(f) == 1:
        t["question"], t["evidence"] = next(iter(f))
        kept.append(t)
print(f"{len(kept)} of {len(table)} questions found uniquely; {len(table) - len(kept)} dropped as ambiguous or missing")

with open(DIR + "label_table_val_text.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0]) + ["question", "evidence"])
    w.writeheader()
    w.writerows(kept)
