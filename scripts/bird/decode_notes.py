#!/usr/bin/env python
"""Decode check: turn every latent message back into words with the sender's own output head.

Message row l is the sender's state immediately before it wrote note token l, so the sender's output
head applied to that row gives the sender's distribution over token l. Taking the most likely token of
every row gives a "decoded note". Two questions:
  1. How much of the real note do the vectors give back, and are schema names (tables, columns) worse
     than ordinary words? The note was sampled at T 0.7, so where the sender was choosing between
     several names the row holds the spread, not the name that was written.
  2. Does an actor that reads words do as well on the decoded note as on the real one? Score it with
     eval_actor.py --arms decoded --decoded_file <out>. Near the text arm: the names are in the
     vectors and the latent actor's reader is the weak part. Near the latent arm: the vectors lose them.

Only the sender's output matrix is loaded (Qwen3-4B ties it to the word table); the stored note_entropy
is recomputed from it as a check that this is the matrix the collector used.

Run from interlat/:
  python /work/ISAC/scripts/bird/decode_notes.py --run_dir data/bird/collect/full --split train \
      --qid_file data/bird/train/full/val_qids.txt --out data/bird/gate/decoded_val.jsonl \
      --summary /work/ISAC/results/bird-4b-gate/decode_val.json

Output: one line per note: id, qid, j, n_tokens, decoded_ids, decoded_text, match (share of positions
where the top token is the written token), names_note / names_decoded (schema names in each text),
gold_names (schema names in the gold SQL), and the per-position classes behind the summary.
"""
import argparse
import glob
import json
import os
import re
import sqlite3
import sys
from collections import defaultdict

import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import message_rows  # noqa: E402


def output_head(model_name):
    """The sender's output matrix [vocab, H], fp32, without loading the rest of the model."""
    from huggingface_hub import snapshot_download
    path = snapshot_download(model_name, local_files_only=True)
    for key in ("lm_head.weight", "model.embed_tokens.weight"):  # tied: only the word table is stored
        for fn in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
            with safe_open(fn, "pt") as f:
                if key in f.keys():
                    return f.get_tensor(key).float(), key
    sys.exit(f"no output matrix found in {path}")


def schema_names(db_path):
    """Table and column names of one database (3+ characters; shorter ones match too much prose)."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    names = set()
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
        names.add(t)
        try:
            names.update(r[1] for r in con.execute(f'PRAGMA table_info("{t}")'))
        except sqlite3.Error:
            pass
    con.close()
    return sorted((n for n in names if len(n) >= 3), key=len, reverse=True)


def name_spans(text, names):
    """Character spans of schema names in text (whole names, case-sensitive, longest first, no overlap)."""
    spans, taken = [], np.zeros(len(text) + 1, bool)
    for n in names:
        for m in re.finditer(r"(?<![A-Za-z0-9_])" + re.escape(n) + r"(?![A-Za-z0-9_])", text):
            if not taken[m.start():m.end()].any():
                taken[m.start():m.end()] = True
                spans.append((m.start(), m.end(), n))
    return sorted(spans)


def names_in(text, names, ignore_case=False):
    flags = re.I if ignore_case else 0
    return sorted(n for n in names
                  if re.search(r"(?<![A-Za-z0-9_])" + re.escape(n) + r"(?![A-Za-z0-9_])", text, flags))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="data/bird/collect/full")
    ap.add_argument("--split", default="dev", choices=["dev", "train"])
    ap.add_argument("--qid_file", default="", help="only the question ids listed in this file")
    ap.add_argument("--rows", default="paper", choices=["paper", "collector"], help="as in the training export")
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (tests)")
    ap.add_argument("--out", required=True, help="decoded notes, one line per note")
    ap.add_argument("--summary", default="", help="small JSON with the totals")
    ap.add_argument("--show", type=int, default=3, help="print this many notes next to their decoded form")
    a = ap.parse_args()
    assert a.rows == "paper", "collector rows are shifted by one (row l predicts token l+1); not handled here"

    import transformers
    cfg = json.load(open(os.path.join(a.run_dir, "config.json")))
    tok = transformers.AutoTokenizer.from_pretrained(cfg["model"])
    W, key = output_head(cfg["model"])
    W = W.to("cuda")
    print(f"[decode] sender {cfg['model']}, output matrix {key} {tuple(W.shape)}", flush=True)

    qs = [json.loads(l) for l in open(os.path.join(a.run_dir, "questions.jsonl"))]
    qs = [q for q in qs if q["split"] == a.split]
    if a.qid_file:
        pos = {q["qid"]: q for q in qs}
        qs = [pos[x] for x in (l.strip() for l in open(a.qid_file)) if x in pos]
    if a.limit:
        qs = qs[: a.limit]
    want = {q["qid"] for q in qs}
    notes = defaultdict(dict)
    ndir = os.path.join(a.run_dir, "notes")
    for fn in sorted(os.listdir(ndir)):
        if fn.endswith(".jsonl"):
            for l in open(os.path.join(ndir, fn)):
                n = json.loads(l)
                if n["qid"] in want:
                    notes[n["qid"]][n["j"]] = n
    sdir = os.path.join(a.run_dir, "states")
    q_at, n_at = {}, {}
    for fn in sorted(os.listdir(sdir)):
        if fn.endswith(".json"):
            idx = json.load(open(os.path.join(sdir, fn)))
            shard = os.path.join(sdir, fn[:-5] + ".safetensors")
            for p, qid in enumerate(idx["questions"]):
                q_at[qid] = (shard, p)
            for e in idx["notes"]:
                n_at[e["id"]] = (shard, e["start"], e["len"])
    handles, names_of = {}, {}

    def handle(shard):
        if shard not in handles:
            handles[shard] = safe_open(shard, "np").__enter__()
        return handles[shard]

    # per-position totals by class: first token of a schema name, later tokens of one, everything else
    tot = {c: {"n": 0, "hit": 0, "p_true": 0.0, "ent": 0.0} for c in ("name_first", "name_rest", "other")}
    name_tot = {"in_note": 0, "kept": 0, "gold": 0, "gold_in_note": 0, "gold_in_decoded": 0}
    ent_err, n_notes, n_exact, n_special, shown = [], 0, 0, 0, 0
    special = set(tok.all_special_ids)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fout:
        for qi, q in enumerate(qs):
            if q["db_id"] not in names_of:
                names_of[q["db_id"]] = schema_names(q["db_path"])
            names = names_of[q["db_id"]]
            gold_names = names_in(q["gold_sql"], names, ignore_case=True)
            for j in sorted(notes[q["qid"]]):
                n = notes[q["qid"]][j]
                shard, start, length = n_at[n["id"]]
                ids = n["token_ids"]
                assert length == len(ids), (n["id"], length, len(ids))
                f = handle(shard)
                H = torch.from_numpy(message_rows(f, q_at[q["qid"]][1], start, length, "paper")).to("cuda")
                logp = torch.log_softmax(H @ W.T, -1)                     # [L, vocab], row l -> token l
                top = logp.argmax(-1)
                true = torch.tensor(ids, device="cuda")
                hit = (top == true).cpu().numpy()
                p_true = logp[torch.arange(len(ids)), true].exp().cpu().numpy()
                ent = -(logp.exp() * logp).sum(-1).cpu().numpy()
                # check against the collector: its entropy for note row l is the entropy of message row l+1
                if length > 1:
                    stored = f.get_slice("note_entropy")[start:start + length - 1]
                    ent_err.append(float(np.abs(ent[1:] - stored).max()))
                dec_ids = top.tolist()
                dec_text = tok.decode(dec_ids)
                n_special += sum(t in special for t in dec_ids)
                # which note tokens sit inside a schema name
                pieces = [tok.decode([t]) for t in ids]
                cls = ["other"] * len(ids)
                if "".join(pieces) == n["text"]:
                    spans, c0 = name_spans(n["text"], names), 0
                    starts = np.cumsum([0] + [len(p) for p in pieces])
                    for s, e, _ in spans:
                        inside = [k for k in range(len(ids)) if starts[k] < e and starts[k + 1] > s
                                  and pieces[k].strip()]
                        for r, k in enumerate(inside):
                            cls[k] = "name_first" if r == 0 else "name_rest"
                for k, c in enumerate(cls):
                    t = tot[c]
                    t["n"] += 1
                    t["hit"] += int(hit[k])
                    t["p_true"] += float(p_true[k])
                    t["ent"] += float(ent[k])
                in_note = names_in(n["text"], names)
                in_dec = names_in(dec_text, names)
                name_tot["in_note"] += len(in_note)
                name_tot["kept"] += len(set(in_note) & set(in_dec))
                name_tot["gold"] += len(gold_names)
                name_tot["gold_in_note"] += len(names_in(n["text"], gold_names, ignore_case=True))
                name_tot["gold_in_decoded"] += len(names_in(dec_text, gold_names, ignore_case=True))
                n_notes += 1
                n_exact += int(hit.all())
                fout.write(json.dumps({
                    "id": n["id"], "qid": q["qid"], "j": j, "n_tokens": len(ids), "decoded_ids": dec_ids,
                    "decoded_text": dec_text, "match": round(float(hit.mean()), 4),
                    "names_note": in_note, "names_decoded": in_dec, "gold_names": gold_names,
                    "miss": [[k, cls[k], pieces[k], tok.decode([dec_ids[k]]), round(float(p_true[k]), 4)]
                             for k in np.flatnonzero(~hit).tolist()],
                }) + "\n")
                if shown < a.show:
                    shown += 1
                    print(f"\n--- {n['id']} ({q['db_id']}), match {hit.mean():.0%}\nNOTE:    {n['text']}\n"
                          f"DECODED: {dec_text}", flush=True)
            if (qi + 1) % 100 == 0:
                print(f"[decode] {qi + 1}/{len(qs)} questions", flush=True)

    def rate(c):
        t = tot[c]
        return {"tokens": t["n"], "top1_match": round(100 * t["hit"] / max(1, t["n"]), 2),
                "mean_p_written": round(t["p_true"] / max(1, t["n"]), 4),
                "mean_entropy": round(t["ent"] / max(1, t["n"]), 4)}

    all_n = sum(t["n"] for t in tot.values())
    summ = {
        "questions": len(qs), "notes": n_notes, "tokens": all_n,
        "top1_match_all": round(100 * sum(t["hit"] for t in tot.values()) / max(1, all_n), 2),
        "notes_decoded_exactly": round(100 * n_exact / max(1, n_notes), 2),
        "special_tokens_in_decoded": n_special,
        "by_class": {c: rate(c) for c in tot},
        "schema_names_in_note": name_tot["in_note"],
        "schema_names_kept_in_decoded": round(100 * name_tot["kept"] / max(1, name_tot["in_note"]), 2),
        "gold_names": name_tot["gold"],
        "gold_names_in_note": round(100 * name_tot["gold_in_note"] / max(1, name_tot["gold"]), 2),
        "gold_names_in_decoded": round(100 * name_tot["gold_in_decoded"] / max(1, name_tot["gold"]), 2),
        "entropy_check_max_abs_diff": round(max(ent_err), 5) if ent_err else None,
    }
    print("\n[decode] " + json.dumps(summ, indent=1))
    if summ["entropy_check_max_abs_diff"] is not None and summ["entropy_check_max_abs_diff"] > 0.05:
        print("[decode] WARNING: recomputed entropies differ from the stored ones; wrong output matrix or row order?")
    if a.summary:
        os.makedirs(os.path.dirname(os.path.abspath(a.summary)), exist_ok=True)
        json.dump(summ, open(a.summary, "w"), indent=1)


if __name__ == "__main__":
    main()
