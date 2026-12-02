#!/usr/bin/env python
"""Score a trained actor on BIRD: write SQL for every (question, note, arm), run it, compare with gold.
The same rows are the switch gate's labels.

Arms (what sits in the message slot):
  latent  the note as the sender's vectors (the rows the actor was trained on)
  wrong   the vectors of another question's note from the same database (content control)
  text    the note's tokens
  none    nothing (<bop><eop>)
  decoded the vectors turned back into tokens with the sender's output head (decode_notes.py, passed
          with --decoded_file), read as words. Tells whether the latent arm's loss is in the vectors
          or in the actor's reading of them.
  mixNN   the first NN% of the note as its tokens, the rest as the sender's vectors (NN = 10 ... 90): the
          training curriculum's mixed slot at a fixed text share, built by the trainer's own mixing code.
          Tells whether the latent arm fails for lack of the names that sit early in the note.

--actor_prompt names gives the actor its database's table and column names in the prompt (the schema run,
2026-12-02; common.actor_prompt). --plain scores an untrained model (--ckpt Qwen/Qwen3-4B-Base) in the same
chat template with no message slot: arm none = the prompt alone, text = the note as plain words after the
trainer's plan line, hint = BIRD's evidence after the question (what the sender saw, as a reference).

The actor's input is built with the trainer's own code: the conversation goes through
data_processor.preprocess_with_position_tracking and the slot is filled by the model wrapper
(_forward_with_hidden_states_curriculum with the mix off, insert_plan_tokens). So the prompt is the
training format by construction; the first question of every run is checked token by token against
the sequence training would have built.

Run from interlat/ (one process per GPU with --part i/n):
  python /work/ISAC/scripts/bird/eval_actor.py --ckpt runs/<run>/checkpoint-N \
      --run_dir data/bird/collect/full --out results_bird/<run>-N --arms latent,wrong,none
  python /work/ISAC/scripts/bird/eval_actor.py --out results_bird/<run>-N --summarize

Output: <out>/rows[.partI-N].jsonl, one line per question x note x arm:
  qid, j, arm, partner (wrong arm), pred_sql, raw, exec_ok, error, correct, new_tokens, and the actor's
  confidence while writing (lp_mean, lp_min, lp_sum = log-probability of its tokens; ent_mean, ent_max)
and <out>/summary.json. `correct` = the predicted query's row set equals the gold query's.
"""
import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
import re
import sys
import time
import zlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "interlat", "core_training"))
from common import (ACTOR_PROMPTS, ACTOR_REPLY, TRAINER_INTRO, actor_prompt, message_rows, result_hash,  # noqa: E402
                    run_sql)

ARMS = ("latent", "wrong", "text", "none", "decoded", "hint")
PLAIN_ARMS = ("none", "text", "hint")
MIX_ARMS = tuple(f"mix{t}0" for t in range(1, 10))
EOS = (151645, 151643)  # <|im_end|>, <|endoftext|>


def extract_sql(text):
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    sql = m.group(1) if m else re.sub(r"^```(?:sql)?", "", text.strip(), flags=re.I)
    return sql.strip()


def run_pred(job):
    db_path, sql = job
    if not sql:
        return False, "empty", None
    rows, err = run_sql(db_path, sql, timeout=30.0)
    return (err is None), err, (result_hash(rows) if rows is not None else None)


def summarize(out):
    rows = []
    for fn in sorted(os.listdir(out)):
        if fn.startswith("rows") and fn.endswith(".jsonl"):
            rows += [json.loads(l) for l in open(os.path.join(out, fn))]
    by_arm = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["correct"] is not None:
            by_arm[r["arm"]][r["qid"]].append(r)
    summ = {"rows": len(rows), "arms": {}}
    for arm, qs in by_arm.items():
        flat = [r for v in qs.values() for r in v]
        diff = defaultdict(list)
        for v in qs.values():
            diff[v[0].get("difficulty") or "all"].append(sum(r["correct"] for r in v) / len(v))
        summ["arms"][arm] = {
            "questions": len(qs), "rows": len(flat),
            "accuracy": round(100 * sum(r["correct"] for r in flat) / len(flat), 2),
            "runs_without_error": round(100 * sum(r["exec_ok"] for r in flat) / len(flat), 2),
            "by_difficulty": {k: round(100 * sum(v) / len(v), 2) for k, v in sorted(diff.items())},
        }
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(f"[eval] {len(rows)} rows in {out}")
    for arm in ARMS + MIX_ARMS:
        if arm in summ["arms"]:
            s = summ["arms"][arm]
            print(f"  {arm:7s} accuracy {s['accuracy']:5.1f}%  runs {s['runs_without_error']:5.1f}%  "
                  f"({s['questions']} questions, {s['rows']} rows)  {s['by_difficulty']}")
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="checkpoint folder written by the trainer (config, weights, hidden_mha_state.pt)")
    ap.add_argument("--run_dir", default="data/bird/collect/full", help="the collection (questions, notes, states)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "train"])
    ap.add_argument("--arms", default="latent,wrong,text,none")
    ap.add_argument("--decoded_file", default="", help="decode_notes.py output, needed for the decoded arm")
    ap.add_argument("--notes", default="0,1,2,3", help="note indices j to score")
    ap.add_argument("--rows", default="paper", choices=["paper", "collector"], help="must match the training export")
    ap.add_argument("--base_name", default="Qwen/Qwen3-4B-Base",
                    help="the --model_name_or_path used in training (it selects the chat template)")
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (tests)")
    ap.add_argument("--qid_file", default="", help="score only the question ids listed in this file, one per line")
    ap.add_argument("--actor_prompt", default="blind", choices=sorted(ACTOR_PROMPTS),
                    help="blind = question only (the first actors); names = plus the database's tables and columns")
    ap.add_argument("--plain", action="store_true",
                    help="untrained model, no message slot; arms none, text, hint (see the top of this file)")
    ap.add_argument("--mix_order", default="paper", choices=["paper", "released"],
                    help="mixNN arms only: the order the actor was trained with (paper = tokens first)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_new", type=int, default=640, help="the longest dev gold reply is 546 tokens")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--part", default="0/1", help="i/n: this process takes every n-th question, offset i")
    ap.add_argument("--summarize", action="store_true", help="only aggregate the rows already in --out")
    a = ap.parse_args()
    if a.summarize:
        summarize(a.out)
        return
    arms = [x for x in a.arms.split(",") if x]
    assert all(x in ARMS + MIX_ARMS for x in arms), arms
    if a.plain:
        assert all(x in PLAIN_ARMS for x in arms), f"--plain takes the arms {PLAIN_ARMS}: {arms}"
    else:
        assert "hint" not in arms, "the hint arm needs --plain"
    js = [int(x) for x in a.notes.split(",")]
    part_i, part_n = map(int, a.part.split("/"))
    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, "rows.jsonl" if part_n == 1 else f"rows.part{part_i}-{part_n}.jsonl")
    pool = mp.get_context("fork").Pool(8)  # before CUDA starts; runs the predicted queries on CPU

    import torch
    import transformers
    from safetensors import safe_open
    from data_processor import preprocess_with_position_tracking
    from hidden_model.custom_model import ModelWithInsertedHiddenState

    # ---- data ----
    qs = [json.loads(l) for l in open(os.path.join(a.run_dir, "questions.jsonl"))]
    qs = [q for q in qs if q["split"] == a.split]
    gold = {}
    for l in open(os.path.join(a.run_dir, "gold.jsonl")):
        g = json.loads(l)
        gold[g["qid"]] = g
    notes = defaultdict(dict)
    ndir = os.path.join(a.run_dir, "notes")
    for fn in sorted(os.listdir(ndir)):
        if fn.endswith(".jsonl"):
            for l in open(os.path.join(ndir, fn)):
                n = json.loads(l)
                notes[n["qid"]][n["j"]] = n
    sdir = os.path.join(a.run_dir, "states")
    q_at, n_at = {}, {}
    for fn in sorted(os.listdir(sdir)):
        if fn.endswith(".json"):
            idx = json.load(open(os.path.join(sdir, fn)))
            shard = os.path.join(sdir, fn[:-5] + ".safetensors")
            for pos, qid in enumerate(idx["questions"]):
                q_at[qid] = (shard, pos)
            for e in idx["notes"]:
                n_at[e["id"]] = (shard, e["start"], e["len"])
    by_db = defaultdict(list)
    for q in qs:
        by_db[q["db_id"]].append(q["qid"])
    decoded = {}
    if "decoded" in arms:
        assert a.decoded_file, "the decoded arm needs --decoded_file"
        for l in open(a.decoded_file):
            d = json.loads(l)
            decoded[(d["qid"], d["j"])] = d["decoded_ids"]

    def partner(q):
        """Another question of the same database, fixed per question (never itself)."""
        peers = by_db[q["db_id"]]
        if len(peers) < 2:
            return None
        i = peers.index(q["qid"])
        return peers[(i + 1 + zlib.crc32(q["qid"].encode()) % (len(peers) - 1)) % len(peers)]

    handles = {}

    def rows_of(qid, j):
        n = notes[qid][j]
        shard, start, length = n_at[n["id"]]
        if shard not in handles:
            handles[shard] = safe_open(shard, "np").__enter__()
        return torch.from_numpy(message_rows(handles[shard], q_at[qid][1], start, length, a.rows))

    if a.qid_file:
        want = [l.strip() for l in open(a.qid_file) if l.strip()]
        pos = {q["qid"]: q for q in qs}
        qs_sel = [pos[x] for x in want if x in pos]
    else:
        qs_sel = qs
    todo_q = qs_sel[: a.limit] if a.limit else qs_sel
    todo_q = todo_q[part_i::part_n]
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path):
            r = json.loads(l)
            done.add((r["qid"], r["j"], r["arm"]))
    work = [(q, j, arm) for q in todo_q for j in js for arm in arms if (q["qid"], j, arm) not in done]
    # 'none' and 'hint' do not depend on the note: score them once per question (stored under the first j)
    work = [w for w in work if w[2] not in ("none", "hint") or w[1] == js[0]]
    # 'wrong' needs another question of the same database; a database with one question has none
    work = [w for w in work if w[2] != "wrong" or partner(w[0]) is not None]
    work.sort(key=lambda w: (notes[w[0]["qid"]][w[1]]["n_tokens"] if w[2] not in ("none", "hint") else 0))
    print(f"[eval] part {a.part}: {len(todo_q)} questions, {len(work)} generations to do, {len(done)} already done",
          flush=True)
    if not work:
        return

    # ---- model: the training wrapper around the saved base model, plus the saved adapter ----
    # 1024 holds every question-only prompt; a schema prompt can be longer (european_football_2 alone is
    # about 800 tokens of names), and the trainer's preprocessing cuts at this length
    tok = transformers.AutoTokenizer.from_pretrained(a.ckpt, model_max_length=1024 if a.actor_prompt == "blind" else 4096,
                                                     padding_side="right", use_fast=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if a.plain:  # the untrained model as published (its word table and output head stay tied)
        # the trainer's tokens (train.py), so the slot marker is one token that build() can drop; ids 151669-71
        # are inside the published word table, which needs no resize
        tok.add_special_tokens({"additional_special_tokens": ["<FIRST_HUMAN_END>", "<bop>", "<eop>"]})
        base = transformers.AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.bfloat16,
                                                                 attn_implementation="sdpa").to("cuda").eval()
        model = None
    else:
        # tie_word_embeddings=False: the trainer replaces every Parameter when it moves the model, which unties
        # the input word table from the output head, and the two are then trained apart (they differ in nearly
        # every row after 50 steps). Loading with the config's default would overwrite one with the other.
        # The released eval code loads the same way.
        base = transformers.AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                                 tie_word_embeddings=False).to("cuda")
        assert base.lm_head.weight.data_ptr() != base.get_input_embeddings().weight.data_ptr()
        pcfg = json.load(open(os.path.join(a.ckpt, "prepended_config.json")))
        model = ModelWithInsertedHiddenState(base, int(pcfg["prepended_length"]), base.config.hidden_size,
                                             prepended_input_dim=base.config.hidden_size)
        st = torch.load(os.path.join(a.ckpt, "hidden_mha_state.pt"), map_location="cpu", weights_only=False)
        for name in ("hidden_mha", "pre_ln", "post_ln", "adaptive_proj"):
            getattr(model, name).load_state_dict(st[name])
        del st
        model = model.to("cuda", torch.bfloat16).eval()
        model.tokenizer = tok
        model.mix_order = a.mix_order  # read by the mixNN arms only; the other arms never mix
    hid = base.config.hidden_size
    emb = base.get_input_embeddings()
    pad = tok.pad_token_id

    def prep(q, reply="", tail=TRAINER_INTRO):
        """Token ids up to the assistant header, the slot position, and the attention mask (the slot
        marker is a masked pad, as in training). `tail` follows the prompt in the human turn."""
        conv = [{"from": "human", "value": actor_prompt(q, a.actor_prompt) + tail},
                {"from": "gpt", "value": reply}]
        with contextlib.redirect_stdout(io.StringIO()):
            d = preprocess_with_position_tracking([conv], tok, a.base_name)
        ids = d["input_ids"][0]
        n = int(ids.ne(pad).nonzero().max()) + 1
        return ids[:n], int(d["human_end_positions"][0])

    # check once: the prompt is a prefix of the sequence training builds for the same question
    q0 = todo_q[0]
    p_ids, p_hep = prep(q0)
    f_ids, f_hep = prep(q0, ACTOR_REPLY.format(sql=q0["gold_sql"]))
    assert p_hep == f_hep and torch.equal(p_ids, f_ids[: len(p_ids)]), "prompt differs from the training sequence"
    assert tok.decode(p_ids[-3:]).endswith("assistant\n"), tok.decode(p_ids[-6:])
    print(f"[eval] prompt check passed ({len(p_ids)} tokens, slot at {p_hep}); tail: {tok.decode(p_ids[-8:])!r}",
          flush=True)

    # Stop a row at the closing ``` of its reply. A short-trained actor does not reliably emit <|im_end|>
    # (the Base model's chat tokens start out untrained), and the SQL is read from inside the fence anyway.
    fence = tok("```", add_special_tokens=False).input_ids
    assert len(fence) == 1, fence

    class FenceStop(transformers.StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return (input_ids == fence[0]).sum(1) >= 2

    stops = transformers.StoppingCriteriaList([FenceStop()])

    # The actor's own confidence while it writes, kept per row as possible gate inputs for a design that
    # tries one channel and falls back on the other: log-probability of each chosen token and the entropy
    # of each step. Greedy decoding picks the most likely token, so its log-probability is the step's max.
    class Confidence(transformers.LogitsProcessor):
        def __init__(self):
            self.lp, self.ent = [], []

        def __call__(self, input_ids, scores):
            logp = torch.log_softmax(scores.float(), -1)
            self.lp.append(logp.max(-1).values)
            self.ent.append(-(logp.exp() * logp).sum(-1))
            return scores

    @torch.no_grad()
    def build(q, j, arm):
        if a.plain:  # no slot: the slot marker's pads are dropped and the message, if any, is plain words
            tail = {"none": "", "text": TRAINER_INTRO + notes[q["qid"]][j]["text"],
                    "hint": "\n\nHint: " + (q.get("evidence") or "")}[arm]
            ids = prep(q, tail=tail)[0]
            ids = ids[ids.ne(pad)].to("cuda")
            return emb(ids), torch.ones(len(ids), device="cuda"), None
        ids, hep = prep(q)
        ids = ids.to("cuda")
        am = ids.ne(pad).long()
        n = notes[q["qid"]][j]
        plan = tok(n["text"], add_special_tokens=False).input_ids
        other, mix = None, None
        if arm == "decoded":
            plan = decoded[(q["qid"], j)]
        if arm in ("text", "decoded"):
            d = model.insert_plan_tokens(ids[None], am[None], None, [hep], [plan[: model.prepended_length]],
                                         keep_empty_slot=True)
            return emb(d["input_ids"])[0], d["attention_mask"][0].float(), None
        if arm == "none":
            h = None
        elif arm == "latent":
            h = rows_of(q["qid"], j)
        elif arm in MIX_ARMS:
            h = rows_of(q["qid"], j)
            mix = 1.0 - int(arm[3:]) / 100  # the trainer's mix_ratio is the latent share
        else:
            other = partner(q)
            h = rows_of(other, j)
        if h is not None:
            h = h[: model.prepended_length]
        model.ratio_list = [] if mix is None else [mix]  # the fixed share the mixing code reads
        e, m, _ = model._forward_with_hidden_states_curriculum(
            ids[None], [plan[: model.prepended_length] or [pad]], am[None], None, None, [hep], [h],
            None, None, None, None, None, mode="normal", build_only=True, disable_mix=mix is None)
        model.ratio_list = []
        return e[0], m[0], other

    # check once per mixNN arm: the slot is the text arm's embeddings up to the cut and the latent arm's after
    for arm in [x for x in arms if x in MIX_ARMS]:
        qc = next(q for q in todo_q if 20 <= notes[q["qid"]][js[0]]["n_tokens"] <= model.prepended_length and
                  len(tok(notes[q["qid"]][js[0]]["text"], add_special_tokens=False).input_ids)
                  == notes[q["qid"]][js[0]]["n_tokens"])
        L, hep_c = notes[qc["qid"]][js[0]]["n_tokens"], prep(qc["question"])[1]
        k = (L * (int(arm[3:]) // 10)) // 10
        e_mix, e_txt, e_lat = (build(qc, js[0], x)[0].float() for x in (arm, "text", "latent"))
        assert e_mix.shape == e_txt.shape == e_lat.shape, (e_mix.shape, e_txt.shape, e_lat.shape)
        diff_t = (e_mix - e_txt).abs().amax(-1).ne(0).nonzero().flatten().tolist()
        diff_l = (e_mix - e_lat).abs().amax(-1).ne(0).nonzero().flatten().tolist()
        assert diff_t and diff_l and min(diff_t) - max(diff_l) == 1 and len(diff_l) == k and len(diff_t) == L - k, \
            f"{arm}: slot is not {k} text positions then {L - k} vectors (differs from text at {diff_t[:3]}.., from latent at {diff_l[:3]}..)"
        print(f"[eval] {arm} check passed on {qc['qid']}: slot at {hep_c}, {k} note tokens as text, then {L - k} vectors",
              flush=True)

    t0 = time.time()
    n_done = 0
    with open(out_path, "a") as fout:
        for b in range(0, len(work), a.batch):
            chunk = work[b:b + a.batch]
            built = [build(*w) for w in chunk]
            T = max(e.shape[0] for e, _, _ in built)
            E = torch.zeros(len(built), T, hid, dtype=torch.bfloat16, device="cuda")
            M = torch.zeros(len(built), T, dtype=torch.long, device="cuda")
            for i, (e, m, _) in enumerate(built):  # left-pad so every row ends at the assistant header
                E[i, T - e.shape[0]:] = e
                M[i, T - e.shape[0]:] = m.long()
            gen = dict(max_new_tokens=a.max_new, eos_token_id=list(EOS), pad_token_id=pad,
                       use_cache=True)  # the saved config has use_cache False (set for training)
            if a.temperature > 0:
                torch.manual_seed(a.seed * 1000003 + b + part_i)
                gen.update(do_sample=True, temperature=a.temperature, top_p=1.0)
            else:
                gen.update(do_sample=False)
            conf = Confidence()
            with torch.no_grad():
                out = base.generate(inputs_embeds=E, attention_mask=M, stopping_criteria=stops,
                                    logits_processor=transformers.LogitsProcessorList([conf]), **gen)
            LP, EN = torch.stack(conf.lp, 1).cpu(), torch.stack(conf.ent, 1).cpu()   # [rows, steps]
            raws, n_new, confs = [], [], []
            for i, row in enumerate(out.tolist()):
                cut = next((k for k, t in enumerate(row) if t in EOS), len(row))
                raws.append(tok.decode(row[:cut], skip_special_tokens=True).strip())
                n_new.append(cut)
                m = max(1, min(cut, LP.shape[1]))
                confs.append({"lp_mean": round(float(LP[i, :m].mean()), 4), "lp_min": round(float(LP[i, :m].min()), 4),
                              "lp_sum": round(float(LP[i, :m].sum()), 3), "ent_mean": round(float(EN[i, :m].mean()), 4),
                              "ent_max": round(float(EN[i, :m].max()), 4)} if a.temperature == 0 else {})
            sqls = [extract_sql(r) for r in raws]
            res = pool.map(run_pred, [(w[0]["db_path"], s) for w, s in zip(chunk, sqls)])
            for (q, j, arm), (_, _, other), raw, sql, k, (ok, err, h), cf in zip(chunk, built, raws, sqls, n_new, res, confs):
                g = gold[q["qid"]]
                correct = None if not g["ok"] else bool(ok and h == g["result_hash"])
                fout.write(json.dumps({
                    "qid": q["qid"], "j": j, "arm": arm, "partner": other, "db_id": q["db_id"],
                    "difficulty": q.get("difficulty"), "pred_sql": sql, "raw": raw, "exec_ok": bool(ok),
                    "error": err, "correct": correct, "new_tokens": k, **cf,
                }) + "\n")
            fout.flush()
            n_done += len(chunk)
            if (b // a.batch) % 10 == 0:
                el = time.time() - t0
                print(f"[eval] {n_done}/{len(work)} in {el:.0f}s, ETA {el / n_done * (len(work) - n_done) / 60:.1f} min",
                      flush=True)
    print(f"[eval] part {a.part} done: {n_done} generations in {time.time() - t0:.0f}s", flush=True)
    if part_n == 1:
        summarize(a.out)


if __name__ == "__main__":
    main()
