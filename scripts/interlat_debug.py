"""Does interlat_math.py's eval build the same actor input as training?

Teacher-forced check on TRAIN problems: build each message the way `eval` does, append the reference
solution, and measure cross-entropy on the solution tokens only. Training reported eval_ce_loss ~0.6
on held-out train problems with mixed (curriculum) messages, so a matching input should land near that.

    python interlat_debug.py --ckpt runs/math-0.5b --hidden_data data/math_train --n 8

Reading it:
  latent/mix CE near text CE (~0.3-1)  -> input matches training; the problem is in generation
  latent/mix CE far above text (> ~3)  -> eval builds the latent message differently from training
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--hidden_data", required=True, help="a TRAIN split, e.g. data/math_train")
    ap.add_argument("--template_model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--repo", default=".")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.repo).resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import interlat_math as im

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, max_len = im.load_actor(args.ckpt, device)
    ds = im.load_hidden_dataset(args.hidden_data)
    meta = im.read_meta(ds)
    solutions = im.load_math_solutions("train")
    emb = model.get_input_embeddings()
    bop = emb(torch.tensor([tok.convert_tokens_to_ids("<bop>")], device=device))
    eop = emb(torch.tensor([tok.convert_tokens_to_ids("<eop>")], device=device))
    end_id = tok.convert_tokens_to_ids("<|im_end|>")

    variants = [("latent", 1.0), ("latent", 0.9), ("latent", 0.5), ("latent", 0.1), ("crosstask", 1.0), ("crosstask", 0.9), ("text", 1.0), ("nocomm", 1.0)]
    junk_ids = [tok(" Iranian", add_special_tokens=False).input_ids[0], tok("system", add_special_tokens=False).input_ids[0]]
    junk = {v: [] for v in variants}
    totals = {v: [] for v in variants}
    first10 = {v: [] for v in variants}
    first_tok = {v: [] for v in variants}
    avg_dist = {v: None for v in variants}  # mean next-token distribution over solution positions
    norms = {"latent rows": [], "plan token embeds": []}
    js = {"crosstask": [], "nocomm": [], "text": []}  # mean per-position JS (nats) vs the pure-latent distribution

    picked = [i for i in range(len(meta)) if meta[i]["task"] in solutions][: args.n]
    for idx in picked:
        m = meta[idx]
        before, after = im.prompt_halves(tok, args.template_model, m["task"])
        target = tok(solutions[m["task"]], add_special_tokens=False).input_ids + [end_id]
        for mode, r in variants:
            with torch.no_grad():
                partner = picked[(picked.index(idx) + 1) % len(picked)]
                msg = im.message(model, tok, mode, ds, idx, partner, m.get("plan", ""), max_len, r)
                prefix = torch.cat([emb(torch.tensor(before, device=device)), bop, msg, eop,
                                    emb(torch.tensor(after, device=device))])
                tgt = torch.tensor(target, device=device)
                x = torch.cat([prefix, emb(tgt)]).unsqueeze(0).to(torch.bfloat16)
                logits = model.base_model(inputs_embeds=x).logits[0].float()
                # position t predicts token t+1: the solution starts right after the prefix
                pred = logits[prefix.shape[0] - 1: prefix.shape[0] - 1 + len(target)]
                totals[(mode, r)].append(F.cross_entropy(pred, tgt).item())
                first10[(mode, r)].append(F.cross_entropy(pred[:10], tgt[:10]).item())
                junk[(mode, r)].append(pred.softmax(-1)[:, junk_ids].sum(-1).mean().item())
                probs = pred.softmax(-1)
                if mode == "latent" and r == 1.0:
                    p_lat = probs
                elif r == 1.0 and mode in js:
                    m_ = 0.5 * (probs + p_lat)
                    js[mode].append((0.5 * (probs * (probs.clamp_min(1e-8).log() - m_.log())).sum(-1)
                                     + 0.5 * (p_lat * (p_lat.clamp_min(1e-8).log() - m_.log())).sum(-1)).mean().item())
                dist = probs.mean(0)
                avg_dist[(mode, r)] = dist if avg_dist[(mode, r)] is None else avg_dist[(mode, r)] + dist
                top = pred[0].topk(3).indices.tolist()
                first_tok[(mode, r)].append(" | ".join(repr(tok.decode([t])) for t in top))
                if mode == "latent" and r == 1.0:
                    norms["latent rows"].append(msg.float().norm(dim=-1).mean().item())
                if mode == "text":
                    norms["plan token embeds"].append(msg.float().norm(dim=-1).mean().item())

    print(f"\nTeacher-forced CE on {len(picked)} TRAIN problems (all tokens | first 10 tokens | avg p(' Iranian' + 'system')):")
    for (mode, r), vals in totals.items():
        label = mode if r == 1.0 else f"{mode} mix={r}"
        f10, j = first10[(mode, r)], junk[(mode, r)]
        print(f"  {label:16s} {sum(vals) / len(vals):.3f} | {sum(f10) / len(f10):.3f} | {sum(j) / len(j):.4f}")
    print("\nTop-3 predicted FIRST answer tokens, first 3 problems:")
    for (mode, r), toks in first_tok.items():
        label = mode if r == 1.0 else f"{mode} mix={r}"
        for t in toks[:3]:
            print(f"  {label:16s} {t}")
    print("\nTop-8 tokens of the mean next-token distribution over solution positions:")
    for (mode, r), d in avg_dist.items():
        label = mode if r == 1.0 else f"{mode} mix={r}"
        vals, ids = (d / len(picked)).topk(8)
        print(f"  {label:16s} " + ", ".join(f"{tok.decode([i])!r}={v:.3f}" for v, i in zip(vals.tolist(), ids.tolist())))
    print("\nMean per-position JS (nats, max ln2=0.693) between pure-latent and:")
    for k, v in js.items():
        print(f"  {k:18s} {sum(v) / len(v):.4f}")
    print("\nMean vector norm in the message slot:")
    for k, v in norms.items():
        print(f"  {k:18s} {sum(v) / len(v):.4f}")
    print(f"  <bop> embedding    {bop.float().norm().item():.4f}")


if __name__ == "__main__":
    main()
