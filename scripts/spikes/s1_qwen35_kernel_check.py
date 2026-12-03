"""S-1 spike: can Qwen3.5 train correctly and fast on this GPU?

Runs forward + backward on random `inputs_embeds` (the path Interlat uses to inject latents)
with one kernel setting per process, saves logits/grad samples, and times it.

  --kernels torch     block fla and causal_conv1d -> transformers' PyTorch fallback
  --kernels fla       fla for the gated delta rule, PyTorch conv
  --kernels fla+conv  fla and causal_conv1d (the fast path)

Compare runs with --compare a.pt b.pt.
"""
import argparse
import json
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3.5-4B-Base")
p.add_argument("--kernels", choices=["torch", "fla", "fla+conv"], default="fla+conv")
p.add_argument("--seq", type=int, default=2048)
p.add_argument("--batch", type=int, default=1)
p.add_argument("--steps", type=int, default=3)
p.add_argument("--grad_ckpt", action="store_true")
p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
p.add_argument("--gen_tokens", type=int, default=64)
p.add_argument("--out", default=None)
p.add_argument("--compare", nargs=2, default=None)
args = p.parse_args()

if args.compare:
    import torch
    a, b = (torch.load(f, map_location="cpu") for f in args.compare)
    print(f"{args.compare[0]}  vs  {args.compare[1]}")
    for key in ("loss",):
        print(f"  {key}: {a[key]:.6f} vs {b[key]:.6f}  (diff {abs(a[key] - b[key]):.2e})")
    la, lb = a["logits"].double(), b["logits"].double()
    d = (la - lb).abs()
    print(f"  logits: max abs diff {d.max():.4f}, mean abs diff {d.mean():.5f}, "
          f"mean |logit| {la.abs().mean():.3f}, top-1 agreement {(la.argmax(-1) == lb.argmax(-1)).float().mean():.4f}")
    for name in a["grads"]:
        ga, gb = a["grads"][name].double().flatten(), b["grads"][name].double().flatten()
        cos = torch.nn.functional.cosine_similarity(ga, gb, dim=0).item()
        rel = ((ga - gb).norm() / ga.norm().clamp_min(1e-12)).item()
        print(f"  grad {name}: cosine {cos:.5f}, rel diff {rel:.4f}, norms {ga.norm():.4e} / {gb.norm():.4e}")
    sys.exit(0)

if args.kernels == "torch":
    sys.modules["fla"] = None  # import fails -> transformers uses its torch path
    sys.modules["causal_conv1d"] = None
elif args.kernels == "fla":
    sys.modules["causal_conv1d"] = None

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq  # noqa: E402

impl = {
    "chunk_gated_delta_rule": getattr(mq, "chunk_gated_delta_rule", None),
    "causal_conv1d_fn": getattr(mq, "causal_conv1d_fn", None),
}
print("transformers", transformers.__version__, "| torch", torch.__version__, "| kernels:", args.kernels)

from transformers import Qwen3_5ForCausalLM  # noqa: E402

DT = torch.bfloat16 if args.dtype == "bf16" else torch.float32

t0 = time.time()
model = Qwen3_5ForCausalLM.from_pretrained(args.model, dtype=DT, device_map="cuda")
print(f"loaded in {time.time() - t0:.0f} s; params {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
model.config.use_cache = False
if args.grad_ckpt:
    model.gradient_checkpointing_enable()
model.train()

H = model.config.hidden_size
V = model.config.vocab_size
g = torch.Generator().manual_seed(0)
emb = model.get_input_embeddings().weight
ids = torch.randint(0, V, (args.batch, args.seq), generator=g)
# token embeddings for the first half, "latent" rows (scaled Gaussian) for the second half
x = emb[ids.cuda()].detach().float().cpu()
half = args.seq // 2
x[:, half:] = torch.randn(args.batch, args.seq - half, H, generator=g) * emb.float().std().item()
x = x.to(DT).cuda()
labels = torch.randint(0, V, (args.batch, args.seq), generator=g).cuda()

watch = {}
for name, prm in model.named_parameters():
    if any(s in name for s in ("layers.0.linear_attn.in_proj_qkvz", "layers.0.linear_attn.in_proj_qkv",
                                "layers.0.linear_attn.A_log", "layers.0.linear_attn.conv1d",
                                "layers.3.self_attn.q_proj", "layers.30.linear_attn.out_proj",
                                "layers.31.mlp.down_proj")):
        watch[name] = prm


def step():
    model.zero_grad(set_to_none=True)
    out = model(inputs_embeds=x, labels=labels)
    out.loss.backward()
    return out


step()  # warm-up (Triton autotune / compile)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
for _ in range(args.steps):
    out = step()
torch.cuda.synchronize()
dt = (time.time() - t0) / args.steps
peak = torch.cuda.max_memory_allocated() / 2**30
tok_s = args.batch * args.seq / dt
print(f"fwd+bwd: {dt:.3f} s/step at batch {args.batch} x {args.seq} tokens ({tok_s:.0f} tok/s), "
      f"peak {peak:.1f} GiB, loss {out.loss.item():.4f}")

# deterministic eval-mode logits for the comparison
model.eval()
with torch.no_grad():
    logits = model(inputs_embeds=x[:1]).logits[0, ::max(1, args.seq // 64)].float().cpu()

gen = None
if args.gen_tokens:
    model.config.use_cache = True
    prompt = x[:1, :256]
    with torch.no_grad():
        model.generate(inputs_embeds=prompt, max_new_tokens=4, do_sample=False)
        torch.cuda.synchronize()
        t0 = time.time()
        model.generate(inputs_embeds=prompt, max_new_tokens=args.gen_tokens, min_new_tokens=args.gen_tokens,
                       do_sample=False)
        torch.cuda.synchronize()
    gen = args.gen_tokens / (time.time() - t0)
    print(f"decode: {gen:.1f} tok/s at batch 1 (256-row embeds prompt)")

res = {"kernels": args.kernels, "dtype": args.dtype, "seq": args.seq, "batch": args.batch, "grad_ckpt": args.grad_ckpt,
       "s_per_step": dt, "tok_per_s": tok_s, "peak_gib": peak, "loss": out.loss.item(), "decode_tok_s": gen,
       "impl": {k: f"{v.__module__}" if v is not None else None for k, v in impl.items()}}
print(json.dumps(res))
if args.out:
    torch.save({**res, "logits": logits, "grads": {k: v.grad.detach().cpu() for k, v in watch.items()}}, args.out)
