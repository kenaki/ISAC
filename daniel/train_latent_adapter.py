#!/usr/bin/env python3
"""Freeze the actor and train only the hidden-state adapter."""

import argparse, json
from pathlib import Path
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from alfworld_baseline_common import read_records, prompt_messages, row_id, actor_target


class LatentAdapter(nn.Module):
    def __init__(self, sender_dim: int, actor_dim: int, heads: int = 8):
        super().__init__()
        if actor_dim % heads: raise ValueError(f"actor hidden size {actor_dim} is not divisible by {heads}")
        self.input = nn.Linear(sender_dim, actor_dim) if sender_dim != actor_dim else nn.Identity()
        self.norm = nn.LayerNorm(actor_dim)
        self.attn = nn.MultiheadAttention(actor_dim, heads, batch_first=True)
        self.output = nn.Sequential(nn.LayerNorm(actor_dim), nn.Linear(actor_dim, actor_dim), nn.GELU(), nn.Linear(actor_dim, actor_dim))
    def forward(self, x):
        x = self.input(x)
        y = self.norm(x)
        y, _ = self.attn(y, y, y, need_weights=False)
        return x + self.output(y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--actor", required=True, help="SFT actor checkpoint")
    ap.add_argument("--hidden-data", required=True, help="JSONL from collect_reasoning_hidden.py")
    ap.add_argument("--actor-data", required=True, help="JSONL from prepare_alfworld_data.py")
    ap.add_argument("--output", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=2048)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.actor, use_fast=False)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.add_special_tokens({"additional_special_tokens": ["<latent_begin>", "<latent_end>"]})
    actor = AutoModelForCausalLM.from_pretrained(args.actor, torch_dtype=dtype, attn_implementation="sdpa" if device == "cuda" else None).to(device).eval()
    actor.resize_token_embeddings(len(tok))
    for p in actor.parameters(): p.requires_grad_(False)
    hidden = {row["id"]: row for row in read_records(args.hidden_data)}
    data = [row for row in read_records(args.actor_data) if row_id(row, 0) in hidden]
    if not data: raise SystemExit("No actor/hidden records matched by id")
    adapter = LatentAdapter(len(hidden[row_id(data[0], 0)]["hidden_state"][0]), actor.config.hidden_size, args.heads).to(device, dtype=dtype)
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr)
    emb = actor.get_input_embeddings()
    b_id, e_id = tok.convert_tokens_to_ids("<latent_begin>"), tok.convert_tokens_to_ids("<latent_end>")
    for epoch in range(args.epochs):
        total = 0.0
        for row in data:
            hrow = hidden[row_id(row, 0)]
            prompt = tok.apply_chat_template(prompt_messages(row, "actor"), tokenize=False, add_generation_prompt=True)
            p = tok(prompt, add_special_tokens=False, truncation=True, max_length=args.max_length//2)["input_ids"]
            target = tok(actor_target(row), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
            hs = torch.tensor(hrow["hidden_state"], device=device, dtype=dtype)
            z = adapter(hs.unsqueeze(0)).squeeze(0)
            prefix = emb(torch.tensor(p + [b_id], device=device)).to(dtype)
            suffix = emb(torch.tensor([e_id] + target, device=device)).to(dtype)
            x = torch.cat([prefix, z, suffix], dim=0).unsqueeze(0)
            labels = torch.full((1, x.shape[1]), -100, device=device, dtype=torch.long)
            labels[0, len(p)+1+len(z)+1:] = torch.tensor(target, device=device)
            out = actor(inputs_embeds=x, labels=labels, use_cache=False, return_dict=True)
            opt.zero_grad(); out.loss.backward(); torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0); opt.step()
            total += float(out.loss.detach())
        print(f"epoch {epoch+1}/{args.epochs}: loss={total/len(data):.4f}")
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    torch.save(adapter.state_dict(), out / "adapter.pt")
    (out / "config.json").write_text(json.dumps({"sender_dim": adapter.input.in_features if isinstance(adapter.input, nn.Linear) else actor.config.hidden_size, "actor_dim": actor.config.hidden_size, "heads": args.heads}))
    tok.save_pretrained(out)


if __name__ == "__main__": main()
