"""LatentMAS shim on Qwen3-0.6B-Base, 4 GSM8K test questions, short generations."""
import itertools

import pytest
import torch

from latcom import lmas

MODEL = "Qwen/Qwen3-0.6B-Base"


@pytest.fixture(scope="module")
def setup():
    wrapper, args = lmas.load_wrapper(MODEL, max_new_tokens=64, generate_bs=4)
    items = list(itertools.islice(lmas.data.load_gsm8k("test"), 4))
    return wrapper, args, items


def test_clone_modules_come_from_latentmas():
    for m in (lmas.data, lmas.models, lmas.utils, lmas.prompts):
        assert m.__file__.startswith(lmas.LATENTMAS_DIR)


@pytest.mark.parametrize("method", ["baseline", "text_mas", "latent_mas"])
def test_method_runs(setup, method):
    wrapper, args, items = setup
    out = lmas.method_for(method, wrapper, args).run_batch(items)
    assert len(out) == 4
    for r in out:
        assert {"correct", "prediction", "raw_prediction"} <= r.keys()
        assert isinstance(r["raw_prediction"], str)
    assert len(wrapper.last_out_tokens) == 4 and max(wrapper.last_out_tokens) <= 64


def _latent_keys(wrapper, args, items):
    """Last-layer keys at the 40 latent positions after the math agent's rollout: [B, heads, 40, hd]."""
    msgs = [lmas.prompts.build_agent_message_hierarchical_latent_mas(
        role="planner", question=it["question"], context="", method="latent_mas", args=args) for it in items]
    _, ids, mask, _ = wrapper.prepare_chat_batch(msgs)
    past = wrapper.generate_latent_batch(ids, mask, latent_steps=40)
    return past[len(past) - 1][0][:, :, -40:, :].float()


def _rel_err(wrapper, args, items):
    one = torch.cat([_latent_keys(wrapper, args, [it]) for it in items])
    four = _latent_keys(wrapper, args, items)
    d, o = (one - four).flatten(1), one.flatten(1)
    return (d.norm(dim=1) / o.norm(dim=1)).max().item()


def test_pad_fix_batch_invariant(setup):
    """Latent rollout at batch 4 matches batch 1 within bf16 noise with pad_fix; as published it does not.
    (Exact text equality is not testable: bf16 kernel differences flip greedy tokens on 0.6B's weak outputs.)"""
    wrapper, args, items = setup
    fixed = _rel_err(wrapper, args, items)
    wrapper.pad_fix, wrapper.tokenizer.padding_side = False, "right"
    try:
        published = _rel_err(wrapper, args, items)
    finally:
        wrapper.pad_fix, wrapper.tokenizer.padding_side = True, "left"
    print(f"latent keys rel. error bs1 vs bs4: pad_fix {fixed:.4f}, as published {published:.4f}")
    assert fixed < 0.1 < published


def test_greedy_is_deterministic(setup):
    wrapper, args, items = setup
    m = lmas.method_for("baseline", wrapper, args)
    a = [r["raw_prediction"] for r in m.run_batch(items[:2])]
    b = [r["raw_prediction"] for r in m.run_batch(items[:2])]
    assert a == b
