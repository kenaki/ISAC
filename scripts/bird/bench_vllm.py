#!/usr/bin/env python
"""Throughput benchmark for writing BIRD sender notes with vLLM (no hidden states:
vLLM cannot return them, so this path needs a teacher-forced HF pass afterwards).
Same questions, prompts and sampling as bench_hf.py.

Run in NVIDIA's vLLM container:
  docker run --rm --gpus all --ipc=host -v ~/.cache/huggingface:/root/.cache/huggingface \
    -v ~/ISAC:/work/ISAC -w /work/ISAC/interlat nvcr.io/nvidia/vllm:26.11-py3 \
    python /work/ISAC/scripts/bird/bench_vllm.py --bird_dir data/bird/raw/dev_20240627 --questions 32 128
"""
import argparse
import json
import os
import random
import sys
import time

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

sys.path.insert(0, os.path.dirname(__file__))
from pilot import SENDER, chat, schema_text  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bird_dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--questions", type=int, nargs="+", default=[32, 128])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max_new", type=int, default=320)
    ap.add_argument("--mem", type=float, default=0.5)
    a = ap.parse_args()

    dev = json.load(open(os.path.join(a.bird_dir, "dev.json")))
    tok = AutoTokenizer.from_pretrained(a.model)
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=6144,
              gpu_memory_utilization=a.mem, enable_prefix_caching=True)
    sp = SamplingParams(n=a.k, temperature=0.7, top_p=0.9, top_k=-1, max_tokens=a.max_new, seed=0)

    schemas = {}
    for nq in a.questions:
        picks = random.Random(0).sample(dev, nq)  # nq=32 gives the HF benchmark's questions
        prompts = []
        for ex in picks:
            db = os.path.join(a.bird_dir, "dev_databases", ex["db_id"], ex["db_id"] + ".sqlite")
            if db not in schemas:
                schemas[db] = schema_text(db)
            prompts.append(chat(tok, SENDER.format(schema=schemas[db], evidence=ex["evidence"],
                                                   question=ex["question"])))
        llm.reset_prefix_cache()
        t0 = time.time()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        dt = time.time() - t0
        n_tok = sum(len(c.token_ids) for o in outs for c in o.outputs)
        n_notes = sum(len(o.outputs) for o in outs)
        print(f"questions {nq:4d}  notes {n_notes}  gen tokens {n_tok}  {dt:6.1f}s  {n_tok/dt:7.1f} tok/s  "
              f"{dt/n_notes:5.2f} s/note  {dt/nq:5.2f} s/question(k={a.k})", flush=True)


if __name__ == "__main__":
    main()
