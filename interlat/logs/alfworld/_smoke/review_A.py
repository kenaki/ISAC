"""Review check A (temporary): the trainer's own preprocessing on every ALFWorld training game.
Run from interlat/:  python logs/alfworld/_smoke/review_A.py data.json out.json
"""
import contextlib
import io
import json
import os
import random
import sys
import time

sys.path.insert(0, "core_training")
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from data_processor import IGNORE_TOKEN_ID, preprocess_with_position_tracking  # noqa: E402
from fastchat.model.model_adapter import get_model_adapter  # noqa: E402

MODEL, MAXLEN, PREP = "Qwen/Qwen3-4B-Base", 2880, 1024
D = "data/alfworld/train/full"
fn, out = sys.argv[1], sys.argv[2]

# tokenizer exactly as core_training/train.py builds it
tok = transformers.AutoTokenizer.from_pretrained(MODEL, model_max_length=MAXLEN, padding_side="right", use_fast=False)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
if tok.pad_token != tok.unk_token and tok.unk_token is not None:
    tok.pad_token = tok.unk_token
else:
    tok.unk_token = tok.pad_token
added = tok.add_special_tokens({"additional_special_tokens": ["<FIRST_HUMAN_END>", "<bop>", "<eop>"]})
tok.padding_side = "right"
ad = get_model_adapter(MODEL)
conv = ad.get_default_conv_template(MODEL)
info = {"file": fn, "tokenizer_class": type(tok).__name__, "len_tokenizer": len(tok), "added": added,
        "pad": [tok.pad_token, tok.pad_token_id], "adapter": type(ad).__name__, "template": conv.name,
        "sep_style": str(conv.sep_style), "roles": list(conv.roles), "system": conv.system_message,
        "ids": {t: tok.convert_tokens_to_ids(t) for t in ["<FIRST_HUMAN_END>", "<bop>", "<eop>"]}}

t = pq.read_table(os.path.join(D, "hidden", "data.parquet"), columns=["task_id", "plan"]).to_pylist()
plan_of = {r["task_id"]: r["plan"] for r in t}
rows_of = {}
ndir = "data/alfworld/collect/full/notes"
for f in sorted(os.listdir(ndir)):
    for l in open(os.path.join(ndir, f)):
        n = json.loads(l)
        if n["j"] == 0 and n["qid"] in plan_of:
            rows_of[n["qid"]] = (n["n_tokens"], n["text"] == plan_of[n["qid"]], n["token_ids"])
goal_of = {}
for l in open("data/alfworld/collect/full/questions.jsonl"):
    q = json.loads(l)
    goal_of[q["qid"]] = q["goal"]

# the merge of make_supervised_data_module (data_processor.py), without the vectors
train_json = json.load(open(os.path.join(D, fn)))
order_in_file = [it["id"] for it in train_json]
for item in train_json:
    c = item["conversations"]
    item["n_turns_raw"] = len(c)
    merged = c[0]["value"] + "\n" + c[2]["value"] if len(c) > 2 else c[0]["value"]
    first = {"from": "human", "value": merged}
    first["value"] += "\n" + "Now, you are given a step-by-step plan to complete this task as follow: "
    c[0] = first
    item["plan"] = plan_of[item["id"]]
    if len(c) > 2:
        del c[1:3]
rng = random.Random(42)
rng.shuffle(train_json)
n_eval = max(1, int(len(train_json) * 0.05))
eval_json, train_only = train_json[:n_eval], train_json[n_eval:]
info["split"] = {"eval": len(eval_json), "train": len(train_only)}


class Spy:
    """Forwards to the tokenizer and keeps the conversation strings the trainer builds."""

    def __init__(self, t):
        self.t, self.convs = t, None

    def __call__(self, text, *a, **k):
        if isinstance(text, list) and self.convs is None:
            self.convs = text
        return self.t(text, *a, **k)

    def __getattr__(self, n):
        return getattr(self.t, n)


res, timing = [], {}
for name, part in (("train", train_only), ("eval", eval_json)):
    spy = Spy(tok)
    buf = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(buf):
        d = preprocess_with_position_tracking([ex["conversations"] for ex in part], spy, MODEL)
    t_pre = time.time() - t0
    t0 = time.time()
    plan_ids = [tok(ex["plan"], add_special_tokens=False).input_ids for ex in part]
    t_plan = time.time() - t0
    timing[name] = {"preprocess_s": round(t_pre, 1), "plan_tokenize_s": round(t_plan, 1)}
    warn = [l for l in buf.getvalue().splitlines() if "tokenization mismatch" in l]
    info.setdefault("mismatch_warnings", {})[name] = len(warn)
    info.setdefault("mismatch_examples", []).extend(warn[:3])
    full_len = [len(tok(cv).input_ids) for cv in spy.convs]
    ids, lab, hep = d["input_ids"], d["labels"], d["human_end_positions"]
    pad = tok.pad_token_id
    for i, ex in enumerate(part):
        nz = ids[i].ne(pad).nonzero()
        used = int(nz.max()) + 1 if nz.numel() else 0
        sup = lab[i].ne(IGNORE_TOKEN_ID)
        n_rows, text_same, coll_ids = rows_of[ex["id"]]
        goal = goal_of[ex["id"]].strip().rstrip(".").lower()
        humans = [tn["value"].lower() for tn in ex["conversations"] if tn["from"] == "human"]
        gpts = [tn["value"].lower() for tn in ex["conversations"] if tn["from"] == "gpt"]
        sl = min(n_rows, PREP)
        res.append({
            "id": ex["id"], "part": name, "full_len": full_len[i], "used": used, "hep": int(hep[i]),
            "n_sup": int(sup.sum()), "plan_tok": len(plan_ids[i]), "rows": n_rows, "text_same": text_same,
            "ids_same": plan_ids[i] == coll_ids, "slot": sl, "total": used + sl + 2,
            "goal_in_first_human": goal in humans[0], "goal_in_later_human": any(goal in h for h in humans[1:]),
            "goal_in_first_gpt": goal in gpts[0] if gpts else False, "goal_in_any_gpt": any(goal in g for g in gpts),
            "n_turns": len(ex["conversations"]), "first_gpt": ex["conversations"][1]["value"][:200],
            "sup_ids_head": lab[i][sup][:14].tolist(),
        })
    if name == "train":
        # show the text around the slot and the first supervised tokens of the first game of the file
        i = [k for k, ex in enumerate(part) if ex["id"] == order_in_file[0]]
        i = i[0] if i else 0
        p = int(hep[i])
        info["sample_id"] = part[i]["id"]
        info["sample_goal"] = goal_of[part[i]["id"]]
        info["before_slot"] = tok.decode(ids[i][max(0, p - 70):p].tolist())
        info["at_slot_and_after"] = tok.decode(ids[i][p:p + 40].tolist())
        info["token_at_slot"] = int(ids[i][p])
        info["label_at_slot"] = int(lab[i][p])
        sup = lab[i].ne(IGNORE_TOKEN_ID).nonzero().flatten().tolist()
        info["first_supervised_span"] = tok.decode(lab[i][sup[0]:sup[0] + 60].masked_fill(lab[i][sup[0]:sup[0] + 60].eq(IGNORE_TOKEN_ID), tok.convert_tokens_to_ids("<eop>")).tolist())
        info["head_ids"] = ids[i][:6].tolist()
        info["head_labels"] = lab[i][:6].tolist()
info["timing"] = timing
json.dump({"info": info, "rows": res}, open(out, "w"))
print(json.dumps(info, indent=1)[:6000])
