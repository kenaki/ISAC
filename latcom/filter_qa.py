"""Filter the candidates with the frozen receiver (LatCom Sec. 4.1, App. B.1).

  python -m latcom.filter_qa --config latcom/configs/paper/data.yaml --split train     # then --split dev

The paper drops two kinds of example:
  single-model-solvable          the backbone answers from the question alone
  pre-compression-unanswerable   the receiver fails even when it gets the sender's information uncompressed
Pass 1 (alone): the receiver reads the question only.
Pass 2 (info), run only for rows that were wrong in pass 1. `filter_info` says what the receiver is given:
  text     the gold documents as text in its prompt
  latent   the sender's uncompressed latent trajectory Z as a prefix (the sender is the same frozen model,
           reading the gold documents and the question, `latent_steps` steps)
Kept = wrong alone and right with the information. Both passes are greedy, `max_new_tokens` new tokens,
scored with data_qa.match.

Reads <data_dir>/candidates/<split>.jsonl. Writes <data_dir>/filter/<split>.jsonl (one line per candidate:
both outputs and flags) and <data_dir>/kept/<split>.jsonl (candidate order). Resumable: candidates already in
the filter log are skipped.
Several GPUs: `--shard i/N` filters every N-th candidate into its own log <split>.<i>of<N>.jsonl and writes no
kept file; a last run without --shard reads all the logs, fills any gap and writes the kept file. It is the
same procedure as one run on one GPU; a few borderline answers can differ, because a greedy bf16 generation
depends slightly on which rows share its batch (true of any change in batch size or order). Candidates are taken in blocks of `block` rows in their shuffled order and sorted
by length inside a block, so batches pad little and a run stopped by `n_<split>_keep` is still a random sample.
"""
import argparse
import json
import math
import time
from pathlib import Path

from latcom import data_qa, lmas
from latcom.common import append_jsonl, load_section, parse_shard, read_jsonl, read_logs

INFO = ("text", "latent")


def generate(wrapper, msgs, max_new_tokens):
    _, ids, mask, _ = wrapper.prepare_chat_batch(msgs, add_generation_prompt=True)
    texts, _ = wrapper.generate_text_batch(ids, mask, max_new_tokens=max_new_tokens)
    return texts


def with_info(wrapper, recv, batch, info, max_new_tokens, steps):
    """Pass 2 outputs for `batch`: the receiver given the gold documents as text, or the sender's raw Z."""
    if info == "text":
        return generate(wrapper, [data_qa.receiver_messages(c["question"], c["gold"]) for c in batch], max_new_tokens)
    from latcom.sender import rollout
    Z = rollout(wrapper, [data_qa.sender_messages(c["question"], c["gold"]) for c in batch], steps=steps)
    return recv.generate(Z, [c["question"] for c in batch], max_new_tokens=max_new_tokens)


def keep(r):
    return (not r["alone_ok"]) and bool(r["info_ok"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--model")
    ap.add_argument("--split", choices=["train", "dev"], required=True)
    ap.add_argument("--subset", type=int, help="process only the first N candidates")
    ap.add_argument("--shard", help="i/N: this process filters share i of N (one process per GPU)")
    ap.add_argument("--set", nargs="*", help="extra key=value config overrides")
    a = ap.parse_args()
    cfg = load_section(a.config, "data", dict(model=a.model, subset=a.subset), a.set)
    shard, n_shards = parse_shard(a.shard)
    root = Path(cfg.get("data_dir", "latcom/data/paper"))
    info = cfg.get("filter_info", "text")
    if info not in INFO:
        raise SystemExit(f"filter_info must be one of {INFO}, got {info!r}")
    bs, mnt = cfg.get("filter_batch", 32), cfg.get("filter_max_new_tokens", 64)
    block, steps = cfg.get("filter_block", 2048), cfg.get("latent_steps", 40)
    keep_n = cfg.get(f"n_{a.split}_keep")  # None = keep every row that passes

    cands = read_jsonl(root / "candidates" / f"{a.split}.jsonl")
    if not cands:
        raise SystemExit(f"no candidates: run python -m latcom.data_qa --split {a.split} first")
    if cfg.get("subset"):
        cands = cands[:cfg["subset"]]
    log_path = root / "filter" / f"{a.split}.jsonl"
    if n_shards > 1:  # this process: every N-th candidate, its own log, its share of the rows to keep
        cands = cands[shard::n_shards]
        keep_n = None if keep_n is None else math.ceil(keep_n / n_shards)
        log_path = root / "filter" / f"{a.split}.{shard}of{n_shards}.jsonl"
    done = read_logs(root / "filter", a.split, lambda r: r.get("info") == info)
    print(f"{a.split}{f' share {shard}/{n_shards}' if n_shards > 1 else ''}: {len(cands)} candidates, "
          f"{sum(c['id'] in done for c in cands)} already filtered, info={info}, "
          f"keep {'all' if keep_n is None else keep_n}", flush=True)

    wrapper = recv = None
    t0, n_new = time.time(), 0
    prior = [done[c["id"]] for c in cands if c["id"] in done]
    n_seen, n_alone, n_kept = len(prior), sum(r["alone_ok"] for r in prior), sum(map(keep, prior))
    for b0 in range(0, len(cands), block):
        if keep_n is not None and sum(keep(done[c["id"]]) for c in cands[:b0] if c["id"] in done) >= keep_n:
            break
        todo = [c for c in cands[b0:b0 + block] if c["id"] not in done]
        todo.sort(key=lambda c: len(data_qa.format_paragraphs(c["gold"])) + len(c["question"]))
        for i in range(0, len(todo), bs):
            if wrapper is None:
                wrapper, _ = lmas.load_wrapper(cfg["model"], stop_ids=(lmas.IM_END,))
                if info == "latent":
                    from latcom.receiver import Receiver
                    recv = Receiver(wrapper)
                t0 = time.time()
            batch = todo[i:i + bs]
            alone = generate(wrapper, [data_qa.receiver_messages(c["question"]) for c in batch], mnt)
            a_ok = [data_qa.match(c["answer"], p, c.get("aliases", ())) for c, p in zip(batch, alone)]
            need = [c for c, ok in zip(batch, a_ok) if not ok]
            preds = dict(zip((c["id"] for c in need), with_info(wrapper, recv, need, info, mnt, steps))) if need else {}
            rows = []
            for c, p1, ok1 in zip(batch, alone, a_ok):
                p2 = preds.get(c["id"])
                rows.append(dict(id=c["id"], source=c["source"], info=info, answer=c["answer"], alone_ok=ok1,
                                 info_ok=None if p2 is None else data_qa.match(c["answer"], p2, c.get("aliases", ())),
                                 alone_pred=p1, info_pred=p2))
            append_jsonl(log_path, rows)
            done.update({r["id"]: r for r in rows})
            n_new += len(rows)
            n_seen, n_alone, n_kept = n_seen + len(rows), n_alone + sum(a_ok), n_kept + sum(map(keep, rows))
            rate = n_new / (time.time() - t0)
            print(f"[{n_seen}/{len(cands)}] {rate:.2f} rows/s  alone right {n_alone}  pass {n_kept}  "
                  f"ETA {(len(cands) - n_seen) / max(rate, 1e-9) / 3600:.1f} h", flush=True)

    if n_shards > 1:
        print(f"{a.split} share {shard}/{n_shards}: done, {n_seen} filtered, {n_kept} pass", flush=True)
        return
    seen = [(c, done[c["id"]]) for c in cands if c["id"] in done]
    kept = [c for c, r in seen if keep(r)]
    if keep_n is not None:
        kept = kept[:keep_n]
    data_qa.write_jsonl(root / "kept" / f"{a.split}.jsonl", kept)
    n = max(len(seen), 1)
    alone_ok = sum(r["alone_ok"] for _, r in seen)
    unans = sum((not r["alone_ok"]) and not r["info_ok"] for _, r in seen)
    print(f"{a.split}: filtered {len(seen)} of {len(cands)}: solved alone {alone_ok} ({100 * alone_ok / n:.1f}%), "
          f"unanswerable with the information {unans} ({100 * unans / n:.1f}%), "
          f"pass {sum(keep(r) for _, r in seen)} ({100 * sum(keep(r) for _, r in seen) / n:.1f}%), "
          f"kept {len(kept)} -> {root / 'kept' / (a.split + '.jsonl')}", flush=True)
    for s in data_qa.SOURCES:
        rs = [r for _, r in seen if r["source"] == s]
        if rs:
            print(f"  {s}: {len(rs)} filtered, pass {sum(map(keep, rs))} ({100 * sum(map(keep, rs)) / len(rs):.1f}%)",
                  flush=True)
    write_quality(root, a.split, cands, seen, kept, info)


def _counts(rows):
    n = len(rows)
    pct = lambda k: round(100 * k / n, 1) if n else None
    alone = sum(r["alone_ok"] for r in rows)
    unans = sum((not r["alone_ok"]) and not r["info_ok"] for r in rows)
    passed = sum(map(keep, rows))
    return dict(filtered=n, solved_alone=alone, solved_alone_pct=pct(alone), unanswerable_with_info=unans,
                unanswerable_with_info_pct=pct(unans), passed=passed, passed_pct=pct(passed))


def write_quality(root, split, cands, seen, kept, info):
    """<data_dir>/quality/filter_<split>.json: what the filter removed and why, overall, by corpus and for
    yes/no questions (a receiver that guesses yes/no is right alone half the time, so few of them pass)."""
    rows = [r for _, r in seen]
    yn = {c["id"] for c, _ in seen if data_qa.is_yes_no(c)}
    q = dict(split=split, info=info, candidates=len(cands), kept=len(kept), all=_counts(rows),
             by_source={s: _counts([r for r in rows if r["source"] == s]) for s in data_qa.SOURCES
                        if any(r["source"] == s for r in rows)},
             yes_no=_counts([r for r in rows if r["id"] in yn]))
    path = Path(root) / "quality" / f"filter_{split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(q, indent=1))
    print(f"  quality report: {path}", flush=True)


if __name__ == "__main__":
    main()
