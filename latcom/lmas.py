"""Shim around an unmodified LatentMAS clone (external/LatentMAS @ 9a9e4d3).

What it changes, without editing the clone:
  - puts the clone first on sys.path (its modules are called data, models, utils, prompts, methods);
  - stubs `vllm` when it is not installed (methods/latent_mas.py imports it unconditionally);
  - builds the argparse Namespace run.py would build (run.py only accepts Qwen3-4B / 14B);
  - GreedyWrapper: greedy decoding (the clone samples), extra stop ids, per-row output token counts,
    and with pad_fix=True a correct attention mask and positions through the latent loop and the
    judger's KV cache (the clone attends to pad positions once a batch has more than one row).
"""
import os
import sys
import types
from argparse import Namespace
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
LATENTMAS_DIR = os.environ.get("LATENTMAS_DIR", str(REPO / "external" / "LatentMAS"))
if LATENTMAS_DIR not in sys.path:
    sys.path.insert(0, LATENTMAS_DIR)

try:
    import vllm  # noqa: F401
except ImportError:
    _stub = types.ModuleType("vllm")
    _stub.SamplingParams = lambda **k: None
    _stub.LLM = None
    sys.modules["vllm"] = _stub

import data  # noqa: E402  (LatentMAS modules, imported after the path is set)
import models  # noqa: E402
import prompts  # noqa: E402
import utils  # noqa: E402
from methods.baseline import BaselineMethod  # noqa: E402
from methods.latent_mas import LatentMASMethod  # noqa: E402
from methods.text_mas import TextMASMethod  # noqa: E402
from models import ModelWrapper, _past_length  # noqa: E402

IM_END = 151645  # <|im_end|>; the Base generation_config stops only on <|endoftext|> (151643)


def make_args(model, task="gsm8k", method="latent_mas", **over):
    """Every field run.py defines, with our defaults (greedy is applied by GreedyWrapper)."""
    a = dict(method=method, model_name=model, max_samples=-1, task=task, prompt="hierarchical",
             device="cuda", split="test", max_new_tokens=2048, latent_steps=40, temperature=0.6,
             top_p=0.95, generate_bs=20, text_mas_context_length=-1, think=False,
             latent_space_realign=True, seed=42, use_vllm=False, enable_prefix_caching=False,
             use_second_HF_model=False, device2="cuda", tensor_parallel_size=1,
             gpu_memory_utilization=0.9)
    a.update(over)
    return Namespace(**a)


class GreedyWrapper(ModelWrapper):
    def __init__(self, model_name, args, *, stop_ids=(IM_END,), pad_fix=True, padding_side=None):
        super().__init__(model_name, torch.device(args.device), use_vllm=False, args=args)
        self.pad_fix = pad_fix
        self.tokenizer.padding_side = padding_side or ("left" if pad_fix else "right")
        self.eos_ids = sorted({self.tokenizer.eos_token_id, *stop_ids})
        self._cache_mask = None   # (cache object, its attention mask) for pad_fix
        self.last_out_tokens = []  # new tokens per row, last generate call (stop token counted)
        self.last_new_ids = None   # raw new ids [B, T] of the last generate call (cpu)
        self.gen_log = []          # every generate call: list of per-row token counts

    def _mask_for(self, past, batch):
        if past is None:
            return torch.ones(batch, 0, dtype=torch.long, device=self.device)
        if self.pad_fix and self._cache_mask is not None and self._cache_mask[0] is past:
            return self._cache_mask[1]
        return torch.ones(batch, _past_length(past), dtype=torch.long, device=self.device)

    @torch.no_grad()
    def generate_latent_batch(self, input_ids, attention_mask=None, *, latent_steps, past_key_values=None):
        if not self.pad_fix:
            return super().generate_latent_batch(input_ids, attention_mask, latent_steps=latent_steps,
                                                 past_key_values=past_key_values)
        assert self.tokenizer.padding_side == "left", "pad_fix reads the last position as the last real token"
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        full = torch.cat([self._mask_for(past_key_values, input_ids.shape[0]), attention_mask.to(self.device)], 1)
        pos = (full.cumsum(-1) - 1).clamp_min(0)[:, -input_ids.shape[1]:]
        out = self.model(input_ids=input_ids, attention_mask=full, position_ids=pos,
                         past_key_values=past_key_values, use_cache=True, output_hidden_states=True)
        past, last = out.past_key_values, out.hidden_states[-1][:, -1, :]
        for _ in range(latent_steps):
            emb = self._apply_latent_realignment(last, self.model).unsqueeze(1)
            full = torch.cat([full, full.new_ones(full.shape[0], 1)], 1)
            pos = full.sum(-1, keepdim=True) - 1
            out = self.model(inputs_embeds=emb, attention_mask=full, position_ids=pos,
                             past_key_values=past, use_cache=True, output_hidden_states=True)
            past, last = out.past_key_values, out.hidden_states[-1][:, -1, :]
        self._cache_mask = (past, full)
        return past

    @torch.no_grad()
    def generate_text_batch(self, input_ids, attention_mask=None, *, max_new_tokens=256,
                            temperature=None, top_p=None, past_key_values=None):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        mask, cache_position = attention_mask, None
        if past_key_values is not None:
            past_len = _past_length(past_key_values)
            cache_position = torch.arange(past_len, past_len + input_ids.shape[1], device=self.device)
            mask = torch.cat([self._mask_for(past_key_values, input_ids.shape[0]), attention_mask], 1)
        out = self.model.generate(
            input_ids=input_ids, attention_mask=mask, max_new_tokens=max_new_tokens,
            do_sample=False, temperature=None, top_p=None, top_k=None,
            pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.eos_ids,
            return_dict_in_generate=True, past_key_values=past_key_values, cache_position=cache_position)
        new = out.sequences[:, input_ids.shape[1]:].cpu()
        is_eos = torch.isin(new, torch.tensor(self.eos_ids))
        counts = [int(r.nonzero()[0]) + 1 if r.any() else new.shape[1] for r in is_eos]
        self.last_new_ids, self.last_out_tokens = new, counts
        self.gen_log.append(counts)
        texts = [self.tokenizer.decode(row, skip_special_tokens=True).strip() for row in new]
        return texts, out.past_key_values


def build_method(name, wrapper, args):
    if name == "baseline":
        return BaselineMethod(wrapper, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                              top_p=args.top_p, generate_bs=args.generate_bs, use_vllm=False, args=args)
    if name == "text_mas":
        return TextMASMethod(wrapper, max_new_tokens_each=args.max_new_tokens, temperature=args.temperature,
                             top_p=args.top_p, generate_bs=args.generate_bs, args=args)
    if name == "latent_mas":
        return LatentMASMethod(wrapper, latent_steps=args.latent_steps, judger_max_new_tokens=args.max_new_tokens,
                               temperature=args.temperature, top_p=args.top_p, generate_bs=args.generate_bs,
                               args=args)
    raise ValueError(name)


def load_wrapper(model, task="gsm8k", method="latent_mas", *, stop_ids=(IM_END,), pad_fix=True, **over):
    """One model load; the method name in args is switched per call by `method_for`."""
    args = make_args(model, task, method, **over)
    return GreedyWrapper(model, args, stop_ids=stop_ids, pad_fix=pad_fix), args


def method_for(name, wrapper, args):
    args = Namespace(**{**vars(args), "method": name})
    return build_method(name, wrapper, args)
