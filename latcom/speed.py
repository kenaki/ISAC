"""Chunk 0 measurements on GSM8K: speed, Base stop behaviour, batch-padding check.

  python -m latcom.speed --model Qwen/Qwen3-4B-Base --n 20 --stop none --methods baseline
  python -m latcom.speed --model Qwen/Qwen3-4B-Base --n 20 --stop im_end
  python -m latcom.speed --model Qwen/Qwen3-4B-Base --pad_check
Questions are the first n of the chunk-1 subset (seed-0 sample of 300 from the 1319 test questions).
"""
import argparse
import itertools
import json
import time

import torch

from latcom import lmas
from latcom.common import subset_indices


def questions(n):
    allq = list(lmas.data.load_gsm8k("test"))
    return [allq[i] for i in subset_indices(len(allq), 300, 0)[:n]]


def after_im_end(ids, tok):
    """Tokens after the first <|im_end|> that are not end-of-text/pad, or None if no <|im_end|>."""
    ids = ids.tolist()
    if lmas.IM_END not in ids:
        return None
    rest = ids[ids.index(lmas.IM_END) + 1:]
    return sum(1 for t in rest if t != tok.eos_token_id)


def truncated_score(text_ids, gold, tok):
    ids = text_ids.tolist()
    if lmas.IM_END in ids:
        ids = ids[: ids.index(lmas.IM_END)]
    pred = lmas.utils.normalize_answer(lmas.utils.extract_gsm8k_answer(tok.decode(ids, skip_special_tokens=True)))
    return bool(pred and gold and pred == gold)


def measure(wrapper, args, method, items, bs):
    m = lmas.method_for(method, wrapper, args)
    wrapper.gen_log = []
    res, last_ids, final_tok, t0 = [], [], [], time.time()
    for i in range(0, len(items), bs):
        res += m.run_batch(items[i:i + bs])
        last_ids += list(wrapper.last_new_ids)
        final_tok += wrapper.last_out_tokens
    torch.cuda.synchronize()
    dt = time.time() - t0
    gen = sum(sum(c) for c in wrapper.gen_log)
    cont = [after_im_end(x, wrapper.tokenizer) for x in last_ids]
    has_end = [c for c in cont if c is not None]
    return dict(
        method=method, n=len(items), bs=bs, stop=wrapper.eos_ids, seconds=round(dt, 1),
        s_per_q=round(dt / len(items), 2), gen_tokens=gen, tok_per_s=round(gen / dt, 1),
        mean_final_tokens=round(sum(final_tok) / len(final_tok), 1),
        hit_max=sum(1 for c in final_tok if c >= args.max_new_tokens) / len(final_tok),
        acc=sum(r["correct"] for r in res) / len(res),
        acc_cut_at_im_end=sum(truncated_score(x, r["gold"], wrapper.tokenizer) for x, r in zip(last_ids, res)) / len(res),
        share_with_im_end=len(has_end) / len(cont),
        share_text_after_im_end=sum(1 for c in has_end if c > 0) / len(cont),
        mean_tokens_after_im_end=round(sum(has_end) / len(has_end), 1) if has_end else None,
    ), res


def pad_check(model, max_new_tokens):
    from transformers import AutoTokenizer
    print("tokenizer default padding_side:", AutoTokenizer.from_pretrained(model).padding_side)
    items = questions(4)
    for pad_fix in (False, True):
        wrapper, args = lmas.load_wrapper(model, pad_fix=pad_fix, max_new_tokens=max_new_tokens)
        m = lmas.method_for("latent_mas", wrapper, args)
        one = [m.run_batch([it])[0] for it in items]
        four = m.run_batch(items)
        same_pred = [a["prediction"] == b["prediction"] for a, b in zip(one, four)]
        same_text = [a["raw_prediction"] == b["raw_prediction"] for a, b in zip(one, four)]
        print(json.dumps(dict(check="latent_mas bs1 vs bs4", pad_fix=pad_fix, padding_side=wrapper.tokenizer.padding_side,
                              same_prediction=same_pred, same_text=same_text,
                              acc_bs1=sum(r["correct"] for r in one), acc_bs4=sum(r["correct"] for r in four),
                              pred_bs1=[r["prediction"] for r in one], pred_bs4=[r["prediction"] for r in four])))
        del wrapper, m
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--bs", type=int, default=20)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--methods", default="baseline,latent_mas,text_mas")
    ap.add_argument("--stop", choices=["none", "im_end"], default="im_end")
    ap.add_argument("--pad_check", action="store_true")
    ap.add_argument("--dump", default=None, help="jsonl of raw outputs")
    a = ap.parse_args()
    if a.pad_check:
        return pad_check(a.model, a.max_new_tokens)
    stop = () if a.stop == "none" else (lmas.IM_END,)
    wrapper, args = lmas.load_wrapper(a.model, stop_ids=stop, max_new_tokens=a.max_new_tokens, generate_bs=a.bs)
    print("padding_side:", wrapper.tokenizer.padding_side, "eos_ids:", wrapper.eos_ids)
    items = questions(a.n)
    for method in a.methods.split(","):
        summary, res = measure(wrapper, args, method, items, a.bs)
        print(json.dumps(summary), flush=True)
        if a.dump:
            with open(a.dump, "a") as f:
                for r in res:
                    f.write(json.dumps(dict(method=method, stop=a.stop, gold=r["gold"], prediction=r["prediction"],
                                            correct=r["correct"], raw=r["raw_prediction"])) + "\n")


if __name__ == "__main__":
    main()
