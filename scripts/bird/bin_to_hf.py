#!/usr/bin/env python
"""Rebuild a checkpoint folder from `pytorch_model.bin` alone (the full state of the trainer's model
wrapper), for a checkpoint whose save was cut short. Writes the base model in HF format,
`hidden_mha_state.pt` and `prepended_config.json` into the same folder; config and tokenizer files
come from a complete checkpoint of the same model (--like). CPU only, about 20 GB of RAM for a 4B model.

  python /work/ISAC/scripts/bird/bin_to_hf.py runs/<run>/checkpoint-N --like runs/<other>/checkpoint-M
"""
import argparse
import os
import shutil

import torch
import transformers

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--like", required=True)
a = ap.parse_args()

sd = torch.load(os.path.join(a.ckpt, "pytorch_model.bin"), map_location="cpu", weights_only=False)
base_sd = {k[len("base_model."):]: v for k, v in sd.items() if k.startswith("base_model.")}
cfg = transformers.AutoConfig.from_pretrained(a.like)
cfg.tie_word_embeddings = False  # the trainer unties the input and output word tables (see eval_actor.py)
model = transformers.AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16)
missing, unexpected = model.load_state_dict(base_sd, strict=False)
assert all("inv_freq" in k for k in unexpected) and not missing, (missing, unexpected)  # rotary buffer only
model.save_pretrained(a.ckpt)
state = {}
for name in ("hidden_mha", "pre_ln", "post_ln", "adaptive_proj"):
    state[name] = {k[len(name) + 1:]: v.clone() for k, v in sd.items() if k.startswith(name + ".")}
    assert state[name], name
state["scale"] = float(state["adaptive_proj"]["scale"])
state["output_scale"] = float(state["adaptive_proj"]["output_scale"])
torch.save(state, os.path.join(a.ckpt, "hidden_mha_state.pt"))
for fn in os.listdir(a.like):
    if fn.endswith((".json", ".txt", ".jinja")) and not os.path.exists(os.path.join(a.ckpt, fn)):
        shutil.copy(os.path.join(a.like, fn), os.path.join(a.ckpt, fn))
print(f"rebuilt {a.ckpt}: {len(base_sd)} base tensors, adapter {sum(len(v) for v in state.values() if isinstance(v, dict))} tensors")
