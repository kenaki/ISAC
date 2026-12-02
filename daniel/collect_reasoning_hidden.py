#!/usr/bin/env python3
"""Run the reasoning model and save one last-layer vector per generated token."""

import argparse, json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from alfworld_baseline_common import read_records, write_jsonl, row_id, prompt_messages, task_text


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, attn_implementation="sdpa" if device == "cuda" else None).to(device).eval()
    rows = []
    for i, row in enumerate(read_records(args.data)):
        msgs = prompt_messages(row, "reasoning")
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt", truncation=True, max_length=args.max_length).to(device)
        out = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=args.temperature > 0,
                             temperature=max(args.temperature, 1e-5), pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id, return_dict_in_generate=True, output_hidden_states=True)
        generated = out.sequences[0, inp.input_ids.shape[1]:]
        text = tok.decode(generated, skip_special_tokens=True)
        vectors = []
        for step in out.hidden_states:
            vectors.append(step[-1][0, -1].float().cpu().tolist())
        rows.append({"id": row_id(row, i), "task": task_text(row), "plan": text, "hidden_state": vectors})
        if (i + 1) % 25 == 0: print(f"{i+1} examples")
    write_jsonl(args.output, rows)
    print(f"Saved {len(rows)} hidden-state records to {args.output}")


if __name__ == "__main__": main()
