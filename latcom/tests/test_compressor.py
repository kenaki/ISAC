"""Compressor on Qwen3-0.6B-Base with random trajectories."""
import gc
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from latcom.compressor import Compressor, realign_from_lm

MODEL = "Qwen/Qwen3-0.6B-Base"
TRAINED = ("slots", "sender_marks", "sep")


@pytest.fixture(scope="module")
def comp():
    torch.manual_seed(0)
    return Compressor(MODEL, K=64, lora={})


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(MODEL)


def rand_z(B, N, m, d, norm, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(B, N, m, d, generator=g)
    return (z / z.norm(dim=-1, keepdim=True) * norm).cuda()


def questions(tok, qs):
    enc = tok(qs, padding=True, return_tensors="pt")
    return enc.input_ids.cuda(), enc.attention_mask.cuda()


def test_realign_matches_latentmas():
    from latcom import lmas
    lm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda()
    W, n = realign_from_lm(lm)
    me = SimpleNamespace(args=Namespace(latent_space_realign=True))
    W_ref, n_ref = lmas.models.ModelWrapper._build_latent_realign_matrix(me, lm, torch.device("cuda"), None)
    assert torch.allclose(W, W_ref) and torch.allclose(n, n_ref)
    del lm
    gc.collect()


def test_shape_and_norm(comp, tok):
    qi, qm = questions(tok, ["Who wrote Hamlet?", "What is the capital of the country next to Spain?"])
    with torch.no_grad():
        M = comp(qi, qm, rand_z(2, 1, 40, 1024, float(comp.target_norm)))
    assert M.shape == (2, 64, 1024) and M.dtype == torch.float32 and torch.isfinite(M).all()
    emb_norm = comp.embed.weight.float().norm(dim=1).mean()
    assert torch.allclose(M.norm(dim=-1), emb_norm.expand(2, 64), rtol=1e-3)


def test_trainables_fp32(comp):
    names = [n for n, p in comp.named_parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in comp.parameters() if p.requires_grad)
    assert set(TRAINED) <= set(names) and any("lora_" in n for n in names)
    assert all(n in TRAINED or "lora_" in n for n in names)
    assert not comp.embed.weight.requires_grad and comp.embed.weight.dtype == torch.bfloat16


def test_padding_does_not_change_a_row(comp, tok):
    """Row 0 alone vs in a batch where row 1 is longer (two senders, longer question): same slots."""
    z = rand_z(2, 2, 40, 1024, float(comp.target_norm), seed=1)
    qi, qm = questions(tok, ["Who wrote Hamlet?", "Which river flows through the city where the author was born?"])
    sm = torch.tensor([[True, False], [True, True]], device="cuda")
    with torch.no_grad():
        both = comp(qi, qm, z, sm)
        q0, m0 = questions(tok, ["Who wrote Hamlet?"])
        alone = comp(q0, m0, z[:1, :1])
    cos = torch.nn.functional.cosine_similarity(both[0], alone[0], dim=-1)
    assert cos.min() > 0.99, cos.min()


def test_backward_grads(comp, tok):
    comp.zero_grad(set_to_none=True)
    qi, qm = questions(tok, ["Who wrote Hamlet?", "Where is Lyon?"])
    z = rand_z(2, 3, 40, 1024, float(comp.target_norm), seed=2)
    sm = torch.tensor([[True, True, False], [True, True, False]], device="cuda")
    M = comp(qi, qm, z, sm)
    (M * torch.randn_like(M)).sum().backward()
    grads = {n: p.grad for n, p in comp.named_parameters() if p.requires_grad}
    assert all(g is not None and torch.isfinite(g).all() for g in grads.values())
    for n in ("slots", "sep"):
        assert grads[n].abs().sum() > 0, n
    assert grads["sender_marks"][:2].abs().sum(-1).min() > 0 and grads["sender_marks"][2:].abs().sum() == 0
    assert sum(float(g.abs().sum()) for n, g in grads.items() if "lora_B" in n) > 0
    comp.zero_grad(set_to_none=True)


def test_save_load_roundtrip(comp, tmp_path):
    from safetensors.torch import load_file
    with torch.no_grad():
        for p in comp.parameters():
            if p.requires_grad:
                p.add_(0.01 * torch.randn_like(p))
    before = comp.trainable_state()
    comp.save_trainable(tmp_path / "c.safetensors")
    keys = set(load_file(str(tmp_path / "c.safetensors")))
    assert keys == set(before) and all(k in TRAINED or "lora_" in k for k in keys)
    with torch.no_grad():
        for p in comp.parameters():
            if p.requires_grad:
                p.zero_()
    comp.load_trainable(tmp_path / "c.safetensors")
    after = comp.trainable_state()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_full_backbone_path(tok):
    c = Compressor(MODEL, K=8, lora=None)
    trainable = [p for p in c.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in trainable)
    assert sum(p.numel() for p in trainable) > 0.4e9 and not c.embed.weight.requires_grad
    qi, qm = questions(tok, ["Who wrote Hamlet?"])
    M = c(qi, qm, rand_z(1, 2, 40, 1024, float(c.target_norm)))  # two senders so sep is used
    M.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
    del c, M, trainable
    gc.collect()
    torch.cuda.empty_cache()
