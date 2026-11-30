#!/usr/bin/env python
"""How far are bf16 sender states from fp32 ones, and is the prompt-sharing state
pass the same as a plain forward? Uses the pilot's notes (prompt v1).

Reference = fp32 forward of prompt + note in one sequence (TF32 off, the
authors' collector default). Compared, on the note rows and on h_1:
  floor        : the reference rounded to bf16 (what the actor reads anyway)
  bf16 full    : bf16 forward of prompt + note in one sequence
  bf16 shared  : bf16 question_states() (prompt once, notes on the cache)
  fp32 shared  : fp32 question_states()

  python /work/ISAC/scripts/bird/check_precision.py --n 8
"""
import argparse
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from common import SENDER_V1, chat, question_states, schema_text  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def compare(a, ref):
    cos = torch.nn.functional.cosine_similarity(a, ref, dim=-1)
    rel = (a - ref).norm(dim=-1) / ref.norm(dim=-1)
    return cos, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bird_dir", default="data/bird/raw/dev_20240627")
    ap.add_argument("--rows", default="data/bird/pilot/pilot_rows.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.rows)][: a.n]
    tok = AutoTokenizer.from_pretrained(a.model)
    items, schemas = [], {}
    for r in rows:
        db = os.path.join(a.bird_dir, "dev_databases", r["db_id"], r["db_id"] + ".sqlite")
        if db not in schemas:
            schemas[db] = schema_text(db)
        prompt = chat(tok, SENDER_V1.format(schema=schemas[db], evidence=r["evidence"], question=r["question"]))
        items.append((tok(prompt)["input_ids"], tok(r["note"], add_special_tokens=False)["input_ids"]))

    res = {}
    for dtype in (torch.float32, torch.bfloat16):
        m = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, device_map="cuda").eval()
        name = "fp32" if dtype == torch.float32 else "bf16"
        full, shared = [], []
        for p, n in items:
            with torch.no_grad():
                hs = m.model(torch.tensor([p + n], device="cuda")).last_hidden_state[0].float().cpu()
            full.append((hs[len(p) - 1], hs[len(p):]))
            h1l, notes = question_states(m, p, [n, n], tok.pad_token_id)  # two copies: exercises the repeat
            shared.append((h1l[-1].float().cpu(), notes[0].float().cpu(), notes[1].float().cpu()))
        res[name] = {"full": full, "shared": shared}
        print(f"{name}: hidden_states entries at h_1 = {h1l.shape[0]}", flush=True)
        del m
        torch.cuda.empty_cache()

    ref = res["fp32"]["full"]
    cases = {
        "floor (fp32 -> bf16 rounding)": [(r[0].bfloat16().float(), r[1].bfloat16().float()) for r in ref],
        "bf16 full forward": res["bf16"]["full"],
        "bf16 shared prompt": [(s[0], s[1]) for s in res["bf16"]["shared"]],
        "fp32 shared prompt": [(s[0], s[1]) for s in res["fp32"]["shared"]],
    }
    n_rows = sum(r[1].shape[0] for r in ref)
    print(f"\n{len(items)} notes, {n_rows} note rows; reference = fp32 full forward")
    print(f"{'case':32s} {'note cos mean':>13s} {'min':>8s} {'rel err mean':>12s} {'p99':>8s} {'h1 cos':>8s} {'h1 rel':>8s}")
    for name, got in cases.items():
        cos = torch.cat([compare(g[1], r[1])[0] for g, r in zip(got, ref)])
        rel = torch.cat([compare(g[1], r[1])[1] for g, r in zip(got, ref)])
        h1c = torch.stack([compare(g[0], r[0])[0] for g, r in zip(got, ref)])
        h1r = torch.stack([compare(g[0], r[0])[1] for g, r in zip(got, ref)])
        print(f"{name:32s} {cos.mean():13.6f} {cos.min():8.5f} {rel.mean():12.5f} {rel.quantile(0.99):8.5f} "
              f"{h1c.mean():8.5f} {h1r.mean():8.5f}")
    same = max((s[1] - s[2]).abs().max().item() for s in res["bf16"]["shared"])
    print(f"\nbf16 shared: max |copy 1 - copy 2| = {same:.3g} (the repeated cache gives identical rows)")


if __name__ == "__main__":
    main()
