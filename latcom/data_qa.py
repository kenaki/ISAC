"""HotpotQA split-evidence data: evidence goes to the sender, the question to the receiver.

Importable by the sender/receiver code: `receiver_messages`, `sender_messages`, `format_paragraphs`,
`target_text`, `match`. Source: hotpotqa/hotpot_qa, config `distractor`.
"""
import random
import re
import string

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."  # as LatentMAS prompts.py
RECEIVER_PROMPT = "Answer the question. Give brief reasoning, then the final answer.\n\nQuestion: {q}\n\nYour response:"
RECEIVER_TEXT_PROMPT = ("Answer the question. Give brief reasoning, then the final answer.\n\n"
                        "Evidence:\n{paragraphs}\n\nQuestion: {q}\n\nYour response:")
SENDER_PROMPT = ("You are a reading agent. Read the evidence and reason step-by-step about what it says "
                 "that helps answer the question.\n\nEvidence:\n{paragraphs}\n\nQuestion: {q}\n\nYour response:")
N_TRAIN_CANDIDATES, N_EVAL_CANDIDATES = 12000, 1000


def format_paragraphs(paragraphs):
    return "\n\n".join(f"{p['title']}: {p['text']}" for p in paragraphs)


def _chat(user):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def receiver_messages(q, paragraphs=None):
    """Receiver prompt as chat messages; with `paragraphs` (list of {title,text}) it is the with-text arm."""
    if paragraphs is None:
        return _chat(RECEIVER_PROMPT.format(q=q))
    return _chat(RECEIVER_TEXT_PROMPT.format(q=q, paragraphs=format_paragraphs(paragraphs)))


def sender_messages(q, paragraphs):
    return _chat(SENDER_PROMPT.format(q=q, paragraphs=format_paragraphs(paragraphs)))


def target_text(support, answer):
    return "Reasoning: " + " ".join(support) + "\nAnswer: " + answer


def normalize(s):
    s = s.lower()
    s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def match(answer, prediction):
    """normalize(answer) in normalize(text after the last 'Answer:' if present, else the whole output)."""
    if "Answer:" in prediction:
        prediction = prediction.rsplit("Answer:", 1)[1]
    a = normalize(answer)
    return bool(a) and a in normalize(prediction)


def make_example(row):
    """One HotpotQA row -> example dict, or None for yes/no answers."""
    if row["answer"].strip().lower() in ("yes", "no"):
        return None
    sf = row["supporting_facts"]
    gold_titles = set(sf["title"])
    ctx = row["context"]
    paras = [{"title": t, "text": " ".join(s).strip()} for t, s in zip(ctx["title"], ctx["sentences"])]
    support = []
    for t, i in zip(sf["title"], sf["sent_id"]):
        sents = ctx["sentences"][ctx["title"].index(t)] if t in ctx["title"] else []
        if 0 <= i < len(sents):
            support.append(sents[i].strip())
    return dict(id=row["id"], question=row["question"], answer=row["answer"],
                gold=[p for p in paras if p["title"] in gold_titles],
                distractors=[p for p in paras if p["title"] not in gold_titles],
                support=support, target=target_text(support, row["answer"]))


def build_examples(rows, n):
    """First n non-yes/no examples of `rows` (already in candidate order)."""
    out = []
    for r in rows:
        ex = make_example(r)
        if ex:
            out.append(ex)
            if len(out) == n:
                break
    return out


def load_candidates(split, n=None, seed=0):
    """split 'train' | 'eval' (HotpotQA validation); seed-0 shuffle, first n non-yes/no examples."""
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train" if split == "train" else "validation")
    order = list(range(len(ds)))
    random.Random(seed).shuffle(order)
    n = n or (N_TRAIN_CANDIDATES if split == "train" else N_EVAL_CANDIDATES)
    # a lazy pass over the shuffled order; ~10% are yes/no so it stops shortly after n
    return build_examples((ds[i] for i in order), n)
