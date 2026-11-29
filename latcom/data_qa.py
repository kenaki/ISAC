"""Split-evidence multi-hop QA data (LatCom App. B): evidence goes to the sender, the question to the receiver.

  python -m latcom.data_qa --config latcom/configs/paper/data.yaml --split train     # then --split dev
Writes <data_dir>/candidates/<split>.jsonl, one row per question, in a seeded shuffled order (so the first N
rows are a random sample of both corpora).

Corpora (paper Sec. 4.1): HotpotQA (`hotpotqa/hotpot_qa`, config `distractor`) and MuSiQue-Ans
(`dgslibisey/MuSiQue`, the official `musique_ans_v1.0_{train,dev}.jsonl` files). `train` = the two train
splits, `dev` = the two validation splits (our held-out set; the paper has none).

Example row:
  id, source ("hotpotqa" | "musique"), question, answer, aliases [str],
  gold        [{title, text}]   documents that contain supporting facts (paper: gold-evidence documents G)
  distractors [{title, text}]   the question's other documents (paper: non-gold documents I)
  support     [{title, text}]   HotpotQA: the annotated supporting sentences, grouped by document;
                                MuSiQue: the supporting paragraphs (its labels are paragraph-level)
`rationales.py` adds `rationale` and `target`. Yes/no questions are kept (App. B.1 names them).

Importable: `receiver_messages`, `sender_messages`, `format_paragraphs`, `target_text`, `match`.
"""
import argparse
import json
import random
import re
import string
import unicodedata
from pathlib import Path

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."  # as LatentMAS prompts.py
RECEIVER_PROMPT = "Answer the question. Give brief reasoning, then the final answer.\n\nQuestion: {q}\n\nYour response:"
RECEIVER_TEXT_PROMPT = ("Answer the question. Give brief reasoning, then the final answer.\n\n"
                        "Evidence:\n{paragraphs}\n\nQuestion: {q}\n\nYour response:")
RECEIVER_MSG_PROMPT = ("Answer the question. Give brief reasoning, then the final answer.\n\n"
                       "Message from the reading agent:\n{message}\n\nQuestion: {q}\n\nYour response:")
SENDER_PROMPT = ("You are a reading agent. Read the evidence and reason step-by-step about what it says "
                 "that helps answer the question.\n\nEvidence:\n{paragraphs}\n\nQuestion: {q}\n\nYour response:")
SOURCES = {"hotpotqa": ("hotpotqa/hotpot_qa", "distractor"), "musique": ("dgslibisey/MuSiQue", None)}
YES_NO = ("yes", "no")


def format_paragraphs(paragraphs):
    return "\n\n".join(f"{p['title']}: {p['text']}" for p in paragraphs)


def _chat(user):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def receiver_messages(q, paragraphs=None):
    """Receiver prompt as chat messages; with `paragraphs` (list of {title,text}) it is the with-text arm."""
    if paragraphs is None:
        return _chat(RECEIVER_PROMPT.format(q=q))
    return _chat(RECEIVER_TEXT_PROMPT.format(q=q, paragraphs=format_paragraphs(paragraphs)))


def receiver_message_messages(q, message):
    """Receiver prompt with the sender's text message (text arm of the evaluation)."""
    return _chat(RECEIVER_MSG_PROMPT.format(q=q, message=message))


def sender_messages(q, paragraphs):
    return _chat(SENDER_PROMPT.format(q=q, paragraphs=format_paragraphs(paragraphs)))


def target_text(rationale, answer):
    """The paper's target format (Eq. 19, Figure 10): `Reasoning: r` then `Answer: a`."""
    return "Reasoning: " + rationale.strip() + "\nAnswer: " + answer.strip()


def normalize(s):
    """Lower case, accents folded (Ramírez = Ramirez), no punctuation, no articles, single spaces."""
    s = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
    s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def match(answer, prediction, aliases=()):
    """Does `prediction` state the gold answer? Looks at the text after the last 'Answer:' if there is one,
    else at the whole output. Yes/no gold: the first standalone yes/no word there must be the gold one.
    Any other gold: the normalized answer, or one of `aliases`, must appear there as whole words."""
    if "Answer:" in prediction:
        prediction = prediction.rsplit("Answer:", 1)[1]
    pred = normalize(prediction)
    gold = normalize(answer)
    if gold in YES_NO:
        first = next((w for w in pred.split() if w in YES_NO), None)
        return first == gold
    padded = f" {pred} "
    return any(a and f" {a} " in padded for a in [gold] + [normalize(x) for x in aliases])


def make_hotpot_example(row):
    """One HotpotQA `distractor` row -> example dict."""
    sf, ctx = row["supporting_facts"], row["context"]
    gold_titles = set(sf["title"])
    paras = [{"title": t, "text": " ".join(s).strip()} for t, s in zip(ctx["title"], ctx["sentences"])]
    by_title = {}
    for t, i in zip(sf["title"], sf["sent_id"]):
        sents = ctx["sentences"][ctx["title"].index(t)] if t in ctx["title"] else []
        if 0 <= i < len(sents):
            by_title.setdefault(t, []).append(sents[i].strip())
    return dict(id=row["id"], source="hotpotqa", question=row["question"], answer=row["answer"], aliases=[],
                gold=[p for p in paras if p["title"] in gold_titles],
                distractors=[p for p in paras if p["title"] not in gold_titles],
                support=[{"title": t, "text": " ".join(s)} for t, s in by_title.items()])


def make_musique_example(row):
    """One MuSiQue-Ans row -> example dict. Supporting evidence is labelled per paragraph."""
    paras = [({"title": p["title"], "text": p["paragraph_text"].strip()}, bool(p["is_supporting"]))
             for p in row["paragraphs"]]
    gold = [p for p, s in paras if s]
    return dict(id=row["id"], source="musique", question=row["question"], answer=row["answer"],
                aliases=list(row.get("answer_aliases") or []), gold=gold,
                distractors=[p for p, s in paras if not s], support=gold)


MAKERS = {"hotpotqa": make_hotpot_example, "musique": make_musique_example}


def is_yes_no(ex):
    return ex["answer"].strip().lower() in YES_NO


def load_source(source, split):
    """The HF split of one corpus: split 'train' | 'dev' (dev = the corpus's validation split)."""
    from datasets import load_dataset
    name, config = SOURCES[source]
    return load_dataset(name, config, split="train" if split == "train" else "validation")


def load_candidates(split, sources=("hotpotqa", "musique"), n=None, seed=0, drop_yes_no=False):
    """Examples of both corpora in one seeded shuffled order; the first n if given (n=None: all).
    drop_yes_no=True is NOT the paper (it keeps them); it exists to rebuild the archived data."""
    sets = {s: load_source(s, split) for s in sources}
    order = [(s, i) for s in sources for i in range(len(sets[s]))]
    random.Random(seed).shuffle(order)
    out = []
    for s, i in order:
        ex = MAKERS[s](sets[s][i])
        if not ex["gold"] or (drop_yes_no and is_yes_no(ex)):
            continue
        out.append(ex)
        if n and len(out) == n:
            break
    return out


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main():
    from latcom.common import load_section
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--split", choices=["train", "dev"], required=True)
    ap.add_argument("--subset", type=int, help="first N of the shuffled candidates (smoke runs)")
    ap.add_argument("--set", nargs="*", help="extra key=value config overrides")
    a = ap.parse_args()
    cfg = load_section(a.config, "data", dict(subset=a.subset), a.set)
    n = cfg.get("subset") or cfg.get(f"n_{a.split}_candidates")
    rows = load_candidates(a.split, tuple(cfg.get("sources", SOURCES)), n, cfg.get("seed", 0),
                           cfg.get("drop_yes_no", False))
    out = Path(cfg.get("data_dir", "latcom/data/paper")) / "candidates" / f"{a.split}.jsonl"
    write_jsonl(out, rows)
    by = {s: sum(r["source"] == s for r in rows) for s in SOURCES}
    print(f"{a.split}: {len(rows)} candidates {by}, yes/no {sum(map(is_yes_no, rows))} -> {out}", flush=True)


if __name__ == "__main__":
    main()
