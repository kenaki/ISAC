"""Write a copy of the ALFWorld eval data whose text plans come from a different (bigger) planner.

Only the `plan` column changes. `task`, `task_id` and `hidden_state` (the 0.5B planner's latents) are copied
unchanged, so the copy is valid for the rollout's `text` variant only, not for latent variants.

The prompt and sampling settings are the ones the original collection used
(data_collection/alfworld_collection.py via scripts/collect_alfworld.sh: temperature 0.7, top_p 0.9, top_k 50,
max_new_tokens 1500, one user turn with no system prompt). The only differences: the planner model, and
several tasks are generated per call.

Run from the Interlat root:
  python logs/gen_text_plans.py --model Qwen/Qwen2.5-14B-Instruct --out_dir data/alfworld_eval_q14b
"""
import argparse
import json
import os
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--src_dir", default="data/alfworld_eval")
p.add_argument("--out_dir", required=True)
p.add_argument("--batch_size", type=int, default=16)
p.add_argument("--max_new_tokens", type=int, default=1500)
p.add_argument("--temperature", type=float, default=0.7)
p.add_argument("--top_p", type=float, default=0.9)
p.add_argument("--top_k", type=int, default=50)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--limit", type=int, default=0, help="only the first N tasks per file; writes plans.jsonl only, no parquet")
args = p.parse_args()

torch.manual_seed(args.seed)
tok = AutoTokenizer.from_pretrained(args.model)
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
model.eval()

# The exact prompt the stored plans were made with: data_collection/alfworld_collection.py,
# ALFWORLD_TEMPLATE in infer_chain() and the hand-written chat frame in agent_generate().
ALFWORLD_TEMPLATE = '\n    Please provide a general plan to solve this task.\n\n\n    The task is: {task}\n    '


def make_prompt(task):
    return '<|im_start|>user\n' + ALFWORLD_TEMPLATE.format(task=task) + '<|im_end|>\n<|im_start|>assistant\n'


def generate(prompts):
    out = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for s in range(0, len(order), args.batch_size):
        idx = order[s:s + args.batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        t0 = time.time()
        with torch.no_grad():
            seq = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=args.temperature,
                                 top_p=args.top_p, top_k=args.top_k, repetition_penalty=1.0, num_beams=1, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        new = seq[:, enc["input_ids"].shape[1]:]
        ntok = int((new != tok.pad_token_id).sum())
        for i, row in zip(idx, new):
            out[i] = tok.decode(row, skip_special_tokens=True)
        dt = time.time() - t0
        print(f"batch {s // args.batch_size + 1}/{-(-len(order) // args.batch_size)}: {len(idx)} tasks, {ntok} new tokens, "
              f"{dt:.0f}s ({ntok / dt:.0f} tok/s)", flush=True)
    return out


os.makedirs(args.out_dir, exist_ok=True)
log = open(os.path.join(args.out_dir, "plans.jsonl"), "w")
for name in ("test.parquet", "validation.parquet"):
    src = os.path.join(args.src_dir, name)
    cols = ["task", "task_id", "plan"] if args.limit else None
    table = pq.read_table(src, columns=cols)
    if args.limit:
        table = table.slice(0, args.limit)
    tasks = table.column("task").to_pylist()
    ids = table.column("task_id").to_pylist()
    old = table.column("plan").to_pylist()
    print(f"== {name}: {len(tasks)} tasks", flush=True)
    new = generate([make_prompt(t) for t in tasks])
    for i, t, o, n in zip(ids, tasks, old, new):
        log.write(json.dumps({"file": name, "task_id": i, "task": t, "old_plan": o, "new_plan": n,
                              "new_plan_tokens": len(tok(n).input_ids)}) + "\n")
    log.flush()
    if not args.limit:
        j = table.schema.get_field_index("plan")
        table = table.set_column(j, table.schema.field(j), pa.array(new, type=table.schema.field(j).type))
        pq.write_table(table, os.path.join(args.out_dir, name))
        print(f"wrote {os.path.join(args.out_dir, name)}", flush=True)
print("DONE", flush=True)
