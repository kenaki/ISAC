#!/usr/bin/env python
"""Throughput benchmark for BIRD sender collection with plain HF on one GPU.

Generation and state capture in one pass: a forward hook on the final norm
records the last-layer state at every decode step (h_1 at prefill = last prompt
position, then the state at each generated token), so no teacher-forced pass.
Prompts are sorted by length to cut padding. Sampling as Interlat's collector
(T 0.7, top-p 0.9), k notes per question via num_return_sequences.

  python /work/ISAC/scripts/bird/bench_hf.py --bird_dir data/bird/raw/dev_20240627 \
      --questions 64 --k 4 --seqs_per_batch 16 32 64
"""
import argparse
import json
import os
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from pilot import SENDER, chat, schema_text  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bird_dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--questions", type=int, default=64)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seqs_per_batch", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--max_new", type=int, default=320)
    a = ap.parse_args()

    dev = json.load(open(os.path.join(a.bird_dir, "dev.json")))
    picks = random.Random(0).sample(dev, a.questions)
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()

    schemas, prompts = {}, []
    for ex in picks:
        db = os.path.join(a.bird_dir, "dev_databases", ex["db_id"], ex["db_id"] + ".sqlite")
        if db not in schemas:
            schemas[db] = schema_text(db)
        prompts.append(chat(tok, SENDER.format(schema=schemas[db], evidence=ex["evidence"], question=ex["question"])))
    lens = [len(tok(p)["input_ids"]) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: lens[i])
    print(f"prompt tokens mean {sum(lens)/len(lens):.0f} max {max(lens)}", flush=True)

    captured = []
    model.model.norm.register_forward_hook(lambda m, i, o: captured.append(o[:, -1, :].detach()))

    for spb in a.seqs_per_batch:
        qpb = max(1, spb // a.k)
        torch.cuda.synchronize()
        t0, n_tok, n_notes = time.time(), 0, 0
        for b in range(0, len(order), qpb):
            idx = order[b:b + qpb]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
            captured.clear()
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=True, temperature=0.7,
                                     top_p=0.9, top_k=0, num_return_sequences=a.k)
            states = torch.stack(captured, 1)  # [seqs, steps, H]; step 0 = h_1
            new = gen[:, enc["input_ids"].shape[1]:]
            keep = (new != tok.pad_token_id).sum(1)
            n_tok += int(keep.sum())
            n_notes += new.shape[0]
            _ = states.to("cpu", torch.bfloat16)
        torch.cuda.synchronize()
        dt = time.time() - t0
        print(f"seqs/batch {spb:4d}  notes {n_notes}  gen tokens {n_tok}  {dt:6.1f}s  "
              f"{n_tok/dt:7.1f} tok/s  {dt/n_notes:5.2f} s/note  {dt/len(order):5.2f} s/question(k={a.k})  "
              f"peak mem {torch.cuda.max_memory_allocated()/2**30:.0f} GiB", flush=True)


if __name__ == "__main__":
    main()
