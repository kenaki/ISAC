#!/usr/bin/env python3
"""Offline ALFWorld-trajectory evaluation for text and latent actor modes."""

import argparse, json
import re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from train_latent_adapter import LatentAdapter
from alfworld_baseline_common import read_records, prompt_messages, row_id, actor_target


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--actor", required=True)
    ap.add_argument("--data", required=True, help="Normalized actor JSONL")
    ap.add_argument("--mode", choices=["text", "latent"], required=True)
    ap.add_argument("--hidden-data")
    ap.add_argument("--adapter")
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    args = ap.parse_args()
    if args.mode == "latent" and (not args.hidden_data or not args.adapter): raise SystemExit("latent mode requires --hidden-data and --adapter")
    device = "cuda" if torch.cuda.is_available() else "cpu"; dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.actor, use_fast=False)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.add_special_tokens({"additional_special_tokens": ["<latent_begin>", "<latent_end>"]})
    actor = AutoModelForCausalLM.from_pretrained(args.actor, torch_dtype=dtype, attn_implementation="sdpa" if device == "cuda" else None).to(device).eval(); actor.resize_token_embeddings(len(tok))
    hidden = {row["id"]: row for row in read_records(args.hidden_data)} if args.hidden_data else {}
    adapter = None
    if args.mode == "latent":
        cfg = json.loads((Path(args.adapter) / "config.json").read_text())
        adapter = LatentAdapter(cfg["sender_dim"], cfg["actor_dim"], cfg["heads"]).to(device, dtype=dtype)
        adapter.load_state_dict(torch.load(Path(args.adapter) / "adapter.pt", map_location=device, weights_only=True)); adapter.eval()
    b_id, e_id = tok.convert_tokens_to_ids("<latent_begin>"), tok.convert_tokens_to_ids("<latent_end>")
    rows = []
    for i, row in enumerate(read_records(args.data)):
        prompt = tok.apply_chat_template(prompt_messages(row, "actor"), tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        x = actor.get_input_embeddings()(ids).to(dtype)
        if args.mode == "latent":
            hs = torch.tensor(hidden[row_id(row, i)]["hidden_state"], device=device, dtype=dtype)
            z = adapter(hs.unsqueeze(0)).squeeze(0)
            x = torch.cat([x[:, :], actor.get_input_embeddings()(torch.tensor([[b_id]], device=device)).to(dtype), z.unsqueeze(0), actor.get_input_embeddings()(torch.tensor([[e_id]], device=device)).to(dtype)], dim=1)
        mask = torch.ones(x.shape[:2], dtype=torch.long, device=device)
        out = actor.generate(inputs_embeds=x, attention_mask=mask, max_new_tokens=args.max_new_tokens,
                             do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        pred = tok.decode(out[0], skip_special_tokens=True).strip()
        gold = actor_target(row).strip()
        norm = lambda s: re.sub(r"\s+", " ", s.lower().strip())
        exact = norm(pred) == norm(gold)
        contains = norm(gold) in norm(pred) or norm(pred) in norm(gold)
        rows.append({"id": row_id(row, i), "mode": args.mode, "prediction": pred, "target": gold,
                     "exact": exact, "normalized_match": contains})
    Path(args.output).parent.mkdir(parents=True, exist_ok=True); Path(args.output).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(json.dumps({"mode": args.mode, "n": len(rows),
                      "exact": sum(r["exact"] for r in rows) / max(len(rows), 1),
                      "normalized_match": sum(r["normalized_match"] for r in rows) / max(len(rows), 1)}))


if __name__ == "__main__": main()
