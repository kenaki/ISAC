"""Trace one MATH test problem through the whole Interlat pipeline and print every stage.

    python interlat_trace.py --ckpt runs/math-0.5b --hidden_data data/math_test --level "Level 2" 2>&1 | tee results/trace.txt

1. SENDER INPUT    the planning prompt the Instruct model received during collection
2. SENDER OUTPUT   the plan text it wrote, and the hidden states we saved ([L, 896])
3. WHAT THE LATENTS SAY   each saved row put through the sender's own output layer (row i predicts plan token i)
4. ADAPTER OUTPUT  the rows after the trained adapter, and the closest actor word to each
5. ACTOR INPUT     the actor's prompt, with the message slot between <bop> and <eop>
6. ACTOR OUTPUT    greedy answers with latent / text / no message, next to the reference solution
"""

import argparse
import sys
from pathlib import Path
from textwrap import dedent

import torch

PLAN_PROMPT = r"""
        You are a mathematical problem-solving planner.

        When you receive a math problem (Question), your task is to output a high-level solution plan (Plan)
        that guides another model to solve the problem in detail.

        IMPORTANT RULES:
        1. Provide a plan only, not the final answer.
        2. Keep the plan abstract and general.
        3. Do not copy or reference any existing solution steps.
        4. Use the exact output format specified.

        Question:
        {question}
        """.strip()  # copied from data_collection/math_collection.py (infer_chain)


def header(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--hidden_data", required=True)
    ap.add_argument("--sender", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--template_model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--level", default="Level 2")
    ap.add_argument("--skip", type=int, default=0, help="take the Nth problem of that level")
    ap.add_argument("--max_new_tokens", type=int, default=400)
    ap.add_argument("--repo", default=".")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.repo).resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import interlat_math as im
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = im.load_hidden_dataset(args.hidden_data)
    meta = im.read_meta(ds)
    solutions = im.load_math_solutions("test")
    rows = [i for i, m in enumerate(meta) if m.get("task_level") == args.level and m["task"] in solutions]
    idx = rows[args.skip]
    partner = rows[args.skip + 1]
    m = meta[idx]
    h = torch.tensor(ds[idx]["hidden_state"], dtype=torch.float32)

    header(f"1. SENDER INPUT ({args.sender})   task_id={m['task_id']}  {m.get('task_level')}  {m.get('task_type')}")
    sender_prompt = "<|im_start|>user\n" + dedent(PLAN_PROMPT).format(question=m["task"]).strip() + "<|im_end|>\n<|im_start|>assistant\n"
    print(sender_prompt)

    header("2. SENDER OUTPUT")
    print("Plan text (sampled at temperature 0.8 during collection):\n")
    print(m["plan"])
    print(f"\nSaved hidden states: shape {list(h.shape)}  (one {h.shape[1]}-number vector per step of writing the plan)")
    print(f"Row norms: mean {h.norm(dim=-1).mean():.1f}, min {h.norm(dim=-1).min():.1f}, max {h.norm(dim=-1).max():.1f}")
    print(f"Row 0, first 8 numbers: {[round(v, 3) for v in h[0, :8].tolist()]}")

    header("3. WHAT THE LATENTS SAY: each row through the sender's own output layer")
    stok = AutoTokenizer.from_pretrained(args.sender)
    sender = AutoModelForCausalLM.from_pretrained(args.sender, torch_dtype=torch.bfloat16).to(device).eval()
    with torch.no_grad():
        ids = sender.lm_head(h.to(device, torch.bfloat16)).argmax(-1).tolist()
    plan_ids = stok(m["plan"], add_special_tokens=False).input_ids
    n = min(len(ids), len(plan_ids))
    match = sum(a == b for a, b in zip(ids[:n], plan_ids[:n])) / max(n, 1)
    print(f"Top word per row, decoded ({len(ids)} rows):\n")
    print(stok.decode(ids[:200]))
    print(f"\nRow i's top word equals plan token i for {match:.0%} of rows. The plan was sampled, so it isn't always the top word.")
    del sender
    torch.cuda.empty_cache()

    header("4. ADAPTER OUTPUT (trained adapter, inside the actor)")
    model, tok, max_len = im.load_actor(args.ckpt, device)
    emb = model.get_input_embeddings()
    with torch.no_grad():
        lat = im.message(model, tok, "latent", ds, idx, partner, m["plan"], max_len)
        E = emb.weight.float()
        cos = torch.nn.functional.normalize(lat.float(), dim=-1) @ torch.nn.functional.normalize(E, dim=-1).T
        best = cos.max(-1)
    print(f"Message: {lat.shape[0]} vectors x {lat.shape[1]}; mean norm {lat.float().norm(dim=-1).mean():.3f} "
          f"(actor word embeddings: {E.norm(dim=-1).mean():.3f})")
    print("Closest actor word to each of the first 20 message vectors (cosine similarity):")
    print("  " + "  ".join(f"{tok.decode([t])!r}:{c:.2f}" for t, c in zip(best.indices[:20].tolist(), best.values[:20].tolist())))
    print(f"Mean best cosine over all rows: {best.values.mean():.2f} (1.0 = exactly a word; ~0.1-0.3 = not like any word)")

    header("5. ACTOR INPUT (Qwen2.5-0.5B Base + adapter)")
    before, after = im.prompt_halves(tok, args.template_model, m["task"])
    print(tok.decode(before) + f"<bop>[ {lat.shape[0]} latent vectors | or the plan as text | or nothing ]<eop>" + tok.decode(after))

    header("6. ACTOR OUTPUT (greedy)")
    bop = emb(torch.tensor([tok.convert_tokens_to_ids("<bop>")], device=device))
    eop = emb(torch.tensor([tok.convert_tokens_to_ids("<eop>")], device=device))
    for mode in ("latent", "text", "crosstask", "nocomm"):
        with torch.no_grad():
            msg = im.message(model, tok, mode, ds, idx, partner, m["plan"], max_len)
            seq = torch.cat([emb(torch.tensor(before, device=device)), bop, msg, eop, emb(torch.tensor(after, device=device))])
        out = im.generate_batch(model, tok, [seq], args.max_new_tokens)[0]
        print(f"\n--- {mode} ({msg.shape[0]} message vectors) ---\n{out[:1200]}")
    print(f"\n--- reference solution ---\n{solutions[m['task']]}")


if __name__ == "__main__":
    main()
