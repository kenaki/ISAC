"""Write the rationale targets with an instruction-following model (LatCom App. B.1, Eq. 19).

  python -m latcom.rationales --config latcom/configs/paper.yaml --split train     # then --split dev

For every kept row: r = Rationale(q, E+, a), "a concise evidence-grounded rationale", and the target is
"Reasoning: r" + newline + "Answer: a" with the dataset's own answer (Figure 10 shows one).
The paper does not name the writer model, its prompt or a length limit. Ours: `rationale_model`, the prompt
below (its one worked example is the paper's Figure 10), greedy decoding, `rationale_max_new_tokens`.
E+ (`rationale_evidence`): "support" = HotpotQA's annotated supporting sentences and MuSiQue's supporting
paragraphs; "gold" = the whole gold documents (what the sender reads).

Opt-out (`rationale_opt_out`): the paper says the rationale is "constrained to remain consistent with the provided
evidence". The writer is told to write only NOT SUPPORTED when the evidence does not state every fact needed to
reach the answer; without that exit it invents the missing link (a hand read of 25 rows found 2 such rationales,
both on rows whose evidence cannot reach the answer). A row it opts out of is written once more from
`rationale_fallback_evidence` (default the whole gold documents, which the sender reads, so a fact outside the
annotated sentences is still one the sender carries); a row it opts out of again is dropped and counted.

Reads <data_dir>/kept/<split>.jsonl. Writes <data_dir>/rationales/<split>.jsonl (one line per attempt: id,
rationale, raw output, flags; resumable, the last line of a row wins) and, once every kept row has been tried:
  <data_dir>/qa/   train -> train_s1.jsonl and train_s2.jsonl, a seeded split by `stage1_frac` (App. A.2 speaks
                   of "the examples allocated to Stage 2"; the share is not stated); dev -> dev.jsonl
  <data_dir>/quality/rationales_<split>.json   counts: accepted, dropped by reason, opt-outs and rescues by
                   source, lengths, answer stated, rationales naming a term the evidence does not contain
  <data_dir>/quality/review_rationales_<split>.md   rows to read by hand: a random sample of accepted rows, the
                   dropped opt-outs, and the rows with unseen terms, each with its question, evidence and answer
Several GPUs: `--shard i/N` writes every N-th row (and its retry) into its own log and stops; a last run without
--shard reads all the logs and writes the qa and quality files.
A row whose rationale is empty or was cut off at the token limit is dropped and counted. With
`rationale_require_answer` a rationale must also state the gold answer (or an alias) in so many words; yes/no
answers are exempt. A rationale that argues for another answer would contradict its own `Answer:` line.
"""
import argparse
import hashlib
import json
import random
import re
import time
import unicodedata
from pathlib import Path

import torch

from latcom import data_qa
from latcom.common import append_jsonl, load_section, parse_shard, read_jsonl, read_logs

SYSTEM = "You are a careful assistant that writes short, faithful rationales for question answering."
OPT_OUT = "NOT SUPPORTED"
OPT_OUT_RULE = f"- If the evidence does not state every fact needed to reach the answer, write only: {OPT_OUT}\n"
PROMPT = """Write a concise rationale that leads from the evidence to the answer of the question.
- Use only facts stated in the evidence.
- State each fact that is needed in one short sentence, then finish with one sentence that draws the conclusion.
- Leave out everything that is not needed for the answer.
- Write the rationale only, as one paragraph.
{opt_out}
Question: Which magazine was started first Arthur's Magazine or First for Women?
Evidence:
Arthur's Magazine: Arthur's Magazine (1844–1846) was an American literary periodical published in Philadelphia in the 19th century.

First for Women: First for Women is a woman's magazine published by Bauer Media Group in the USA. The magazine was started in 1989.
Answer: Arthur's Magazine
Rationale: Arthur's Magazine was published from 1844 to 1846. First for Women was started in 1989. Since 1844 is earlier than 1989, Arthur's Magazine was started first.

Question: {q}
Evidence:
{evidence}
Answer: {a}
Rationale:"""
EVIDENCE = ("support", "gold")


def prompt_id(opt_out):
    """Short hash of the writer prompt: log lines written with another prompt are not reused on resume."""
    text = SYSTEM + PROMPT.replace("{opt_out}", OPT_OUT_RULE if opt_out else "")
    return hashlib.sha1(text.encode()).hexdigest()[:8]


def evidence_of(ex, evidence="support"):
    """(name, paragraphs) the writer is given: the support sentences, or the gold documents when a row has none."""
    if evidence == "support" and ex.get("support"):
        return "support", ex["support"]
    return "gold", ex["gold"]


def writer_messages(ex, evidence="support", opt_out=False):
    user = PROMPT.format(q=ex["question"], evidence=data_qa.format_paragraphs(evidence_of(ex, evidence)[1]),
                         a=ex["answer"], opt_out=OPT_OUT_RULE if opt_out else "")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def clean(text):
    """The writer's output -> one paragraph of rationale: no label, no answer line, single spaces."""
    t = re.sub(r"^\s*(rationale|reasoning)\s*:\s*", "", text.strip(), flags=re.I)
    t = re.split(r"\n\s*answer\s*:", t, flags=re.I)[0]
    t = t.strip().split("\n\n")[0]
    return " ".join(t.split())


def is_opt_out(raw):
    """The writer declined: its output starts with NOT SUPPORTED (any case) or says it in capitals anywhere."""
    t = clean(raw)
    return t.upper().startswith(OPT_OUT) or OPT_OUT in raw


# Capitalised words that start sentences or join facts; they are not names, so their absence from the evidence
# says nothing.
COMMON = set("""a an and as at because both but by either for from he her his however in it its neither nor of on
or since she so that the their them then there therefore these they this those thus to was were which while who
whose with yes no not although also after before during each given""".split())
TERM = re.compile(r"\b(?:[A-Z][\w'’.-]*\w|[A-Z]|\d[\d,.]*\d|\d)\b")
POSSESSIVE = re.compile(r"['’]s?$")


def _fold(s):
    s = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
    return re.sub(r"[\"'’‘“”`,]", "", s)


def unseen_terms(rationale, *sources):
    """Names and numbers in the rationale that appear in none of `sources` (evidence, question, answer).
    A cheap check for invented entities; it cannot see an invented relation between names that are there."""
    src = _fold(" ".join(sources))
    out = []
    for m in TERM.finditer(rationale):
        t = _fold(POSSESSIVE.sub("", m.group())).strip(".-")   # Chelsea's -> chelsea
        if t and t not in COMMON and t not in src and t not in out:
            out.append(t)
    return out


def mark_unseen(ex, r):
    """Sets r['unseen'] against the evidence the row was written from. Done at assembly, so the check can change
    without rewriting the logs."""
    _, paras = evidence_of(ex, r.get("evidence", "support"))
    r["unseen"] = (unseen_terms(r["rationale"], data_qa.format_paragraphs(paras), ex["question"], ex["answer"])
                   if r["rationale"] else [])
    return r


def load_writer(name, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(device).eval()
    return tok, model


@torch.no_grad()
def write_batch(tok, model, batch, evidence, max_new_tokens, opt_out=False):
    """-> list of (rationale, raw, finished) for the examples in `batch`."""
    texts = [tok.apply_chat_template(writer_messages(ex, evidence, opt_out), tokenize=False, add_generation_prompt=True)
             for ex in batch]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    stop = sorted({tok.eos_token_id} | ({tok.convert_tokens_to_ids("<|im_end|>")} if "<|im_end|>" in tok.get_vocab() else set()))
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                         top_k=None, pad_token_id=tok.pad_token_id, eos_token_id=stop)
    new = out[:, enc.input_ids.shape[1]:]
    finished = torch.isin(new, torch.tensor(stop, device=new.device)).any(1).tolist()
    raws = [tok.decode(r, skip_special_tokens=True) for r in new]
    return [(clean(r), r, f) for r, f in zip(raws, finished)]


def log_row(ex, rationale, raw, finished, evidence, *, model, pid, opt_out, n_tokens, retry_of=None):
    """One log line. An opt-out has no rationale; it counts as finished (the model stopped on purpose)."""
    unsup = bool(opt_out) and is_opt_out(raw)
    r = "" if unsup else rationale
    row = dict(id=ex["id"], model=model, prompt=pid, evidence=evidence_of(ex, evidence)[0], rationale=r, raw=raw,
               finished=bool(finished or unsup), unsupported=unsup, tokens=n_tokens(r) if r else 0,
               has_answer=data_qa.match(ex["answer"], r, ex.get("aliases", ())) if r else False,
               yes_no=data_qa.is_yes_no(ex))
    mark_unseen(ex, row)
    if retry_of:
        row["retry_of"] = retry_of   # the evidence of the attempt the writer opted out of
    return row


def accept(r, need_answer=False):
    """Decided at assembly, not in the log, so the rule can change without rewriting."""
    return (bool(r["rationale"]) and r["finished"] and not r.get("unsupported")
            and (r["has_answer"] or r.get("yes_no") or not need_answer))


def drop_reason(r, need_answer=False):
    if accept(r, need_answer):
        return None
    if r.get("unsupported"):
        return "unsupported"
    if not r["rationale"]:
        return "empty"
    if not r["finished"]:
        return "cut_off"
    return "no_answer"


def assemble(root, split, kept, done, cfg):
    """Kept rows + their rationale -> the qa files. Returns {file name: number of rows}."""
    rows = []
    for ex in kept:
        r = done[ex["id"]]
        if r["ok"]:
            rows.append(dict(ex, rationale=r["rationale"], target=data_qa.target_text(r["rationale"], ex["answer"])))
    if split != "train":
        files = {f"{split}.jsonl": rows}
    else:
        order = list(range(len(rows)))
        random.Random(cfg.get("seed", 0)).shuffle(order)
        s1 = set(order[:round(cfg.get("stage1_frac", 0.5) * len(rows))])
        files = {"train_s1.jsonl": [r for i, r in enumerate(rows) if i in s1],
                 "train_s2.jsonl": [r for i, r in enumerate(rows) if i not in s1]}
    for name, rs in files.items():
        data_qa.write_jsonl(root / "qa" / name, rs)
    return {name: len(rs) for name, rs in files.items()}


def _pct(a, b):
    return round(100 * a / b, 1) if b else None


def quality(kept, done, need_answer=False):
    """Counts for <data_dir>/quality/rationales_<split>.json; `done[id]` must hold `ok`."""
    rs = [(ex, done[ex["id"]]) for ex in kept]
    ok = [r for _, r in rs if r["ok"]]
    toks = sorted(r["tokens"] for r in ok) or [0]
    span = [r for r in ok if not r.get("yes_no")]
    reasons = {}
    for _, r in rs:
        k = drop_reason(r, need_answer)
        if k:
            reasons[k] = reasons.get(k, 0) + 1

    def group(items):
        n = len(items)
        first_out = sum(bool(r.get("retry_of")) or bool(r.get("unsupported")) for _, r in items)
        rescued = sum(bool(r.get("retry_of")) and r["ok"] for _, r in items)
        dropped_out = sum(bool(r.get("unsupported")) for _, r in items)
        return dict(rows=n, accepted=sum(r["ok"] for _, r in items), accepted_pct=_pct(sum(r["ok"] for _, r in items), n),
                    opted_out_first=first_out, opted_out_first_pct=_pct(first_out, n),
                    rescued_by_fallback=rescued, dropped_unsupported=dropped_out,
                    dropped_unsupported_pct=_pct(dropped_out, n))

    by_source = {s: group([(e, r) for e, r in rs if e.get("source") == s]) for s in data_qa.SOURCES}
    unseen = [r for r in ok if r.get("unseen")]
    return dict(
        kept_rows=len(rs), accepted=len(ok), accepted_pct=_pct(len(ok), len(rs)), dropped=reasons,
        all=group(rs), by_source={s: g for s, g in by_source.items() if g["rows"]},
        yes_no=group([(e, r) for e, r in rs if r.get("yes_no")]),
        evidence_of_accepted={k: sum(r.get("evidence") == k for r in ok) for k in EVIDENCE},
        tokens=dict(median=toks[len(toks) // 2], p90=toks[int(0.9 * (len(toks) - 1))], max=toks[-1]),
        answer_stated=dict(n=sum(r["has_answer"] for r in span), of=len(span),
                           pct=_pct(sum(r["has_answer"] for r in span), len(span))),
        unseen_terms=dict(rows=len(unseen), pct=_pct(len(unseen), len(ok)),
                          top=sorted({t for r in unseen for t in r["unseen"]},
                                     key=lambda t: -sum(t in r["unseen"] for r in unseen))[:20]),
        model=next((r["model"] for _, r in rs), None), prompt=next((r.get("prompt") for _, r in rs), None))


def _entry(ex, r, title):
    _, paras = evidence_of(ex, r.get("evidence", "support"))
    ev = "\n".join(f"> **{p['title']}**: {p['text'][:1200]}" for p in paras)
    body = r["rationale"] or f"*(no rationale: {r['raw'].strip()[:200]!r})*"
    notes = []
    if r.get("retry_of"):
        notes.append(f"opted out on `{r['retry_of']}`, rewritten from `{r['evidence']}`")
    if r.get("unseen"):
        notes.append("names/numbers not in the evidence: " + ", ".join(f"`{t}`" for t in r["unseen"]))
    note = f"\n\n*{'; '.join(notes)}*" if notes else ""
    return (f"### {title} · {ex.get('source', '?')} · `{ex['id']}`\n\n**Q:** {ex['question']}  \n"
            f"**Gold answer:** {ex['answer']}\n\n**Evidence given (`{r.get('evidence')}`):**\n{ev}\n\n"
            f"**Rationale:** {body}{note}\n")


def review(kept, done, n=30, seed=0):
    """Markdown for a hand read: n random accepted rows, up to n dropped opt-outs, up to n rows with unseen terms."""
    rng = random.Random(seed)
    rs = [(ex, done[ex["id"]]) for ex in kept]
    acc = [x for x in rs if x[1]["ok"]]
    out = [x for x in rs if x[1].get("unsupported")]
    uns = [x for x in acc if x[1].get("unseen")]
    rescued = [x for x in acc if x[1].get("retry_of")]
    parts = ["# Rationale review\n",
             f"{len(acc)} accepted of {len(rs)} kept rows; {len(out)} dropped as NOT SUPPORTED; {len(rescued)} rescued "
             f"by the fallback evidence; {len(uns)} accepted rows name something the evidence does not contain.\n",
             "Read each rationale against its evidence: every fact must be stated there, and the last sentence must "
             "reach the gold answer.\n"]
    for title, items in [("Accepted, random sample", rng.sample(acc, min(n, len(acc)))),
                         ("Dropped: the writer said NOT SUPPORTED twice", rng.sample(out, min(n, len(out)))),
                         ("Rescued by the fallback evidence", rng.sample(rescued, min(n, len(rescued)))),
                         ("Accepted, but naming terms not in the evidence", rng.sample(uns, min(n, len(uns))))]:
        parts.append(f"\n## {title} ({len(items)})\n")
        parts += [_entry(ex, r, f"{i + 1}") for i, (ex, r) in enumerate(items)]
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--split", choices=["train", "dev"], required=True)
    ap.add_argument("--subset", type=int, help="first N kept rows only")
    ap.add_argument("--shard", help="i/N: this process writes share i of N (one process per GPU)")
    ap.add_argument("--set", nargs="*", help="extra key=value config overrides")
    a = ap.parse_args()
    cfg = load_section(a.config, "data", dict(subset=a.subset), a.set)
    shard, n_shards = parse_shard(a.shard)
    root = Path(cfg.get("data_dir", "latcom/data/paper"))
    evidence = cfg.get("rationale_evidence", "support")
    fallback = cfg.get("rationale_fallback_evidence", "gold")
    for k, v in [("rationale_evidence", evidence), ("rationale_fallback_evidence", fallback)]:
        if v is not None and v not in EVIDENCE:
            raise SystemExit(f"{k} must be one of {EVIDENCE}, got {v!r}")
    opt_out = bool(cfg.get("rationale_opt_out", True))
    pid = prompt_id(opt_out)
    bs, mnt = cfg.get("rationale_batch", 32), cfg.get("rationale_max_new_tokens", 128)
    need_answer = bool(cfg.get("rationale_require_answer", False))
    kept = read_jsonl(root / "kept" / f"{a.split}.jsonl")
    if not kept:
        raise SystemExit(f"no kept rows: run python -m latcom.filter_qa --split {a.split} first")
    if cfg.get("subset"):
        kept = kept[:cfg["subset"]]
    log_path = root / "rationales" / (f"{a.split}.jsonl" if n_shards == 1 else f"{a.split}.{shard}of{n_shards}.jsonl")
    done = read_logs(root / "rationales", a.split,
                     lambda r: r.get("model") == cfg["rationale_model"] and r.get("prompt") == pid)
    mine = kept if n_shards == 1 else kept[shard::n_shards]   # every N-th row by position, independent of progress
    length = lambda ex: len(data_qa.format_paragraphs(evidence_of(ex, evidence)[1]))
    todo = sorted((ex for ex in mine if ex["id"] not in done), key=length)
    tag = f"{a.split}{f' share {shard}/{n_shards}' if n_shards > 1 else ''}"
    print(f"{tag}: {len(kept)} kept rows, {len(todo)} to write with {cfg['rationale_model']} "
          f"(prompt {pid}, opt-out {'on' if opt_out else 'off'}, fallback {fallback})", flush=True)

    writer = {}

    def run(rows, ev, what, retry=False):
        if not rows:
            return
        if not writer:
            writer["tok"], writer["model"] = load_writer(cfg["rationale_model"])
        tok, model = writer["tok"], writer["model"]
        n_tok = lambda s: len(tok(s, add_special_tokens=False).input_ids)
        t0 = time.time()
        for i in range(0, len(rows), bs):
            batch = rows[i:i + bs]
            out = [log_row(ex, r, raw, fin, ev, model=cfg["rationale_model"], pid=pid, opt_out=opt_out,
                           n_tokens=n_tok, retry_of=done[ex["id"]]["evidence"] if retry else None)
                   for ex, (r, raw, fin) in zip(batch, write_batch(tok, model, batch, ev, mnt, opt_out))]
            append_jsonl(log_path, out)
            done.update({r["id"]: r for r in out})
            n = i + len(batch)
            rate = n / (time.time() - t0)
            n_out = sum(done[ex["id"]].get("unsupported", False) for ex in rows[:n])
            print(f"[{what} {n}/{len(rows)}] {rate:.2f} rows/s  not supported {n_out}  "
                  f"ETA {(len(rows) - n) / rate / 3600:.1f} h", flush=True)

    run(todo, evidence, "write")
    if opt_out and fallback:   # one more try from the fallback evidence for rows the writer opted out of
        again = [ex for ex in mine if done.get(ex["id"], {}).get("unsupported")
                 and done[ex["id"]]["evidence"] != evidence_of(ex, fallback)[0]]
        if again:
            print(f"{tag}: {len(again)} rows NOT SUPPORTED from {evidence}; writing them again from {fallback}",
                  flush=True)
        run(sorted(again, key=lambda ex: len(data_qa.format_paragraphs(evidence_of(ex, fallback)[1]))),
            fallback, "retry", retry=True)
    if writer:
        del writer["model"]
        torch.cuda.empty_cache()

    if n_shards > 1:
        print(f"{tag}: done", flush=True)
        return
    missing = [ex["id"] for ex in kept if ex["id"] not in done]
    if missing:
        raise SystemExit(f"{a.split}: {len(missing)} kept rows have no rationale yet (a share did not finish?)")
    for ex in kept:
        r = mark_unseen(ex, done[ex["id"]])
        r["ok"] = accept(r, need_answer)
    counts = assemble(root, a.split, kept, done, cfg)
    q = quality(kept, done, need_answer)
    q.update(split=a.split, qa_files=counts, config={k: cfg.get(k) for k in (
        "rationale_model", "rationale_evidence", "rationale_fallback_evidence", "rationale_opt_out",
        "rationale_max_new_tokens", "rationale_require_answer")})
    qdir = root / "quality"
    qdir.mkdir(parents=True, exist_ok=True)
    (qdir / f"rationales_{a.split}.json").write_text(json.dumps(q, indent=1, ensure_ascii=False))
    (qdir / f"review_rationales_{a.split}.md").write_text(review(kept, done, cfg.get("quality_review_n", 30),
                                                                 cfg.get("seed", 0)))
    g = q["all"]
    print(f"{a.split}: {q['accepted']} of {q['kept_rows']} rationales accepted ({q['accepted_pct']}%); dropped "
          f"{q['dropped'] or 'none'}; NOT SUPPORTED at first {g['opted_out_first']} ({g['opted_out_first_pct']}%), "
          f"rescued from {fallback} {g['rescued_by_fallback']}; tokens median {q['tokens']['median']}, 90th "
          f"percentile {q['tokens']['p90']}; gold answer stated in {q['answer_stated']['n']} of "
          f"{q['answer_stated']['of']} non-yes/no; {q['unseen_terms']['rows']} accepted rows name terms not in "
          f"the evidence -> {counts}", flush=True)
    for s, gs in q["by_source"].items():
        print(f"  {s}: {gs['rows']} rows, accepted {gs['accepted']} ({gs['accepted_pct']}%), "
              f"dropped NOT SUPPORTED {gs['dropped_unsupported']} ({gs['dropped_unsupported_pct']}%)", flush=True)
    print(f"  quality report: {qdir / f'rationales_{a.split}.json'}; read by hand: "
          f"{qdir / f'review_rationales_{a.split}.md'}", flush=True)


if __name__ == "__main__":
    main()
