#!/usr/bin/env python
"""Stage 2 of the BIRD collection: the sender writes k notes per question (vLLM).

Reads <run_dir>/questions.jsonl and config.json, writes <run_dir>/notes/part_NNNN.jsonl,
one row per note: id, qid, j, token_ids (generated ids, closing <|im_end|> removed),
text, n_tokens, finish, flags, attempts. A note that contains SQL, starts thinking
or hits the token cap is resampled up to `retries` times with a new seed; the last
attempt is kept either way and its flags say what is wrong. Finished parts are
skipped, so the stage resumes after a crash.

Run in NVIDIA's vLLM container (see run_collect.sh).
"""
import argparse
import json
import os
import sys
import time
import zlib

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

sys.path.insert(0, os.path.dirname(__file__))
from common import note_flags  # noqa: E402

EOS_IDS = {151645, 151643}  # <|im_end|>, <|endoftext|>
RETRY_ON = ("has_sql", "has_think", "capped")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--part", type=int, default=1024, help="questions per output part")
    ap.add_argument("--mem", type=float, default=0.6)
    a = ap.parse_args()

    cfg = json.load(open(os.path.join(a.run_dir, "config.json")))
    s = cfg["sampling"]
    qs = [json.loads(l) for l in open(os.path.join(a.run_dir, "questions.jsonl"))]
    os.makedirs(os.path.join(a.run_dir, "notes"), exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    max_len = max(q["prompt_tokens"] for q in qs) + s["max_new_tokens"] + 16
    llm = LLM(model=cfg["model"], dtype="bfloat16", max_model_len=max_len, gpu_memory_utilization=a.mem,
              enable_prefix_caching=True, seed=s["seed"])

    def params(n, seed):
        return SamplingParams(n=n, temperature=s["temperature"], top_p=s["top_p"], top_k=s.get("top_k") or -1,
                              max_tokens=s["max_new_tokens"], seed=seed)

    def unpack(c):
        ids = list(c.token_ids)
        if ids and ids[-1] in EOS_IDS:
            ids = ids[:-1]
        capped = c.finish_reason == "length"
        text = tok.decode(ids, skip_special_tokens=False)
        return {"token_ids": ids, "text": text, "n_tokens": len(ids), "finish": c.finish_reason,
                "flags": note_flags(text, ids, capped)}

    t_start, done_q = time.time(), 0
    n_parts = (len(qs) + a.part - 1) // a.part
    for p in range(n_parts):
        out = os.path.join(a.run_dir, "notes", f"part_{p:04d}.jsonl")
        chunk = qs[p * a.part:(p + 1) * a.part]
        if os.path.exists(out):
            done_q += len(chunk)
            continue
        t0 = time.time()
        prompts = {q["qid"]: TokensPrompt(prompt_token_ids=tok(q["prompt"])["input_ids"]) for q in chunk}
        seed0 = {q["qid"]: (zlib.crc32(q["qid"].encode()) + s["seed"]) % 2**31 for q in chunk}
        outs = llm.generate([prompts[q["qid"]] for q in chunk],
                            [params(s["k"], seed0[q["qid"]]) for q in chunk], use_tqdm=False)
        notes = {}
        for q, o in zip(chunk, outs):
            for j, c in enumerate(o.outputs):
                notes[(q["qid"], j)] = dict(unpack(c), attempts=1)
        for r in range(1, s["retries"] + 1):
            bad = [key for key, n in notes.items() if any(n["flags"][f] for f in RETRY_ON)]
            if not bad:
                break
            outs = llm.generate([prompts[qid] for qid, _ in bad],
                                [params(1, (seed0[qid] + 1000 * r + j) % 2**31) for qid, j in bad], use_tqdm=False)
            for (qid, j), o in zip(bad, outs):
                notes[(qid, j)] = dict(unpack(o.outputs[0]), attempts=r + 1)
        with open(out + ".tmp", "w") as f:
            for (qid, j), n in notes.items():
                f.write(json.dumps({"id": f"{qid}-n{j}", "qid": qid, "j": j, **n}) + "\n")
        os.replace(out + ".tmp", out)
        done_q += len(chunk)
        vals = list(notes.values())
        el = time.time() - t_start
        print(f"[notes] part {p + 1}/{n_parts}: {len(chunk)} questions in {time.time() - t0:.0f}s; "
              f"mean {sum(v['n_tokens'] for v in vals) / len(vals):.0f} tokens; still flagged "
              + ", ".join(f"{f} {sum(v['flags'][f] for v in vals)}" for f in ("has_sql", "has_think", "capped",
                                                                                 "mentions_hint"))
              + f"; {done_q}/{len(qs)} questions, elapsed {el / 60:.0f} min", flush=True)
    print("[notes] done", flush=True)


if __name__ == "__main__":
    main()
