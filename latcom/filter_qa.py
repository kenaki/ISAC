"""Filter HotpotQA candidates with the frozen receiver (greedy, 64 new tokens).

  python -m latcom.filter_qa --config latcom/configs/qa_4b.yaml --model Qwen/Qwen3-4B-Base --split eval
Passes: receiver alone, receiver with gold paragraphs as text. Eval keeps the first `n_eval_keep` candidates
(shuffle order) with alone_ok=false and with_text_ok=true. Train is written unfiltered (first `n_train_keep`)
unless `filter_train: true`. Resumable through <out_dir>/filter_log.jsonl.
"""
import argparse
import json
import time
from pathlib import Path

from latcom import data_qa, lmas
from latcom.common import append_jsonl, load_config, read_jsonl


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def generate(wrapper, msgs, max_new_tokens):
    _, ids, mask, _ = wrapper.prepare_chat_batch(msgs, add_generation_prompt=True)
    texts, _ = wrapper.generate_text_batch(ids, mask, max_new_tokens=max_new_tokens)
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--model")
    ap.add_argument("--split", choices=["train", "eval"], required=True)
    ap.add_argument("--subset", type=int, help="process only the first N candidates")
    ap.add_argument("--out_dir")
    a = ap.parse_args()
    cfg = load_config(a.config, dict(model=a.model, subset=a.subset, out_dir=a.out_dir))
    out = Path(cfg.get("out_dir", "latcom/data/qa"))
    bs, mnt = cfg.get("batch_size", 20), cfg.get("max_new_tokens", 64)
    train = a.split == "train"
    n_cand = cfg.get("n_train_candidates" if train else "n_eval_candidates",
                     data_qa.N_TRAIN_CANDIDATES if train else data_qa.N_EVAL_CANDIDATES)
    cands = data_qa.load_candidates(a.split, n_cand)
    if cfg.get("subset"):
        cands = cands[:cfg["subset"]]
    print(f"{a.split}: {len(cands)} candidates", flush=True)

    if train and not cfg.get("filter_train", False):
        keep = cands[:cfg.get("n_train_keep", 10000)]
        write_jsonl(out / "train.jsonl", keep)
        print(f"train: {len(cands)} candidates -> {len(keep)} kept unfiltered", flush=True)
        return

    log_path = out / "filter_log.jsonl"
    done = {r["id"]: r for r in read_jsonl(log_path) if r["split"] == a.split}
    keep_n = cfg.get("n_train_keep", 10000) if train else cfg.get("n_eval_keep", 300)
    ok = lambda r: (r["with_text_ok"] if train else (not r["alone_ok"] and r["with_text_ok"]))
    wrapper, _ = lmas.load_wrapper(cfg["model"], stop_ids=(lmas.IM_END,))
    t0, nb = time.time(), 0
    for i in range(0, len(cands), bs):
        if sum(ok(r) for r in done.values()) >= keep_n:
            break
        batch = [c for c in cands[i:i + bs] if c["id"] not in done]
        if not batch:
            continue
        alone = generate(wrapper, [data_qa.receiver_messages(c["question"]) for c in batch], mnt)
        wtext = generate(wrapper, [data_qa.receiver_messages(c["question"], c["gold"]) for c in batch], mnt)
        rows = [dict(id=c["id"], split=a.split, alone_ok=data_qa.match(c["answer"], p1),
                     with_text_ok=data_qa.match(c["answer"], p2), answer=c["answer"],
                     alone_pred=p1, with_text_pred=p2) for c, p1, p2 in zip(batch, alone, wtext)]
        append_jsonl(log_path, rows)
        done.update({r["id"]: r for r in rows})
        nb += 1
        print(f"[{i + len(batch)}/{len(cands)}] {(time.time() - t0) / nb:.1f}s/batch  "
              f"processed {len(done)} kept {sum(ok(r) for r in done.values())}", flush=True)

    kept = [c for c in cands if c["id"] in done and ok(done[c["id"]])][:keep_n]
    write_jsonl(out / f"{a.split}.jsonl", kept)
    proc = [done[c["id"]] for c in cands if c["id"] in done]
    print(f"{a.split}: {len(cands)} candidates, processed {len(proc)}, "
          f"alone wrong {sum(not r['alone_ok'] for r in proc)}, with-text right {sum(r['with_text_ok'] for r in proc)}, "
          f"alone wrong & text right {sum(ok(r) for r in proc)}, kept {len(kept)}", flush=True)


if __name__ == "__main__":
    main()
