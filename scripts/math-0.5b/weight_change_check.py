"""How much of the actor actually moved during training?

Compares a train.py run (its pytorch_model.bin, wrapper format) with the base model. In a run with
fp32 master weights nearly every entry of every tensor changes; in the pure-bf16 run
(runs/math-0.5b) only 3-18% did and the RMSNorm weights changed 0.0%, because an AdamW step of
~1e-5 is below half a bf16 rounding step for most weights.

    python weight_change_check.py runs/<run or checkpoint dir> [Qwen/Qwen2.5-0.5B]
"""

import sys
import torch
from transformers import AutoModelForCausalLM

run = sys.argv[1]
base_name = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen2.5-0.5B"

sd = torch.load(f"{run}/pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True)
base = AutoModelForCausalLM.from_pretrained(base_name, torch_dtype=torch.float32).state_dict()
print("dtypes in saved state dict:", {str(v.dtype) for v in sd.values()})

names = [
    "model.embed_tokens.weight", "lm_head.weight",
    "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.q_proj.bias",
    "model.layers.12.mlp.down_proj.weight", "model.layers.12.input_layernorm.weight", "model.norm.weight",
]
print(f"{'tensor':40s} {'frac_changed':>12s} {'mean|diff|':>10s} {'mean|w|':>9s}")
for n in names:
    f = sd["base_model." + n].float()
    b = base[n if n in base else "model.embed_tokens.weight"].float()
    m = min(f.shape[0], b.shape[0])
    d = (f[:m] - b[:m]).abs()
    print(f"{n.replace('model.layers.', 'L'):40s} {(d > 0).float().mean().item():12.4f} {d.mean().item():10.2e} {f.abs().mean().item():9.3e}")
