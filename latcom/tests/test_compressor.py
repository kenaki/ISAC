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
    return Compressor(MODEL, K=64, lora={}, readout="realign")   # ours; the paper's defaults: test_paper_defaults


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


def test_sender_prompt_relay(comp, tok):
    """sender_ids puts each sender's prompt embeddings before its latent steps (relay prompt+latent):
    the slots then depend on the prompt, and batching with a longer prompt does not change a row."""
    z = rand_z(2, 1, 40, 1024, float(comp.target_norm), seed=4)
    qi, qm = questions(tok, ["Who wrote Hamlet?", "Who wrote Hamlet?"])

    def ids(text):
        return torch.tensor(tok(text, add_special_tokens=False).input_ids)
    a = ids("Evidence: Hamlet is a tragedy written by William Shakespeare around 1600.")
    b = ids("Evidence: Lyon is a city in France.")
    with torch.no_grad():
        base = comp(qi, qm, z)
        both = comp(qi, qm, z, sender_ids=[[a], [b]])
        alone_a = comp(qi[:1], qm[:1], z[:1], sender_ids=[[a]])
        alone_b = comp(qi[:1], qm[:1], z[:1], sender_ids=[[b]])
    cos = torch.nn.functional.cosine_similarity
    assert both.shape == base.shape == (2, 64, 1024)
    assert cos(both[0], alone_a[0], dim=-1).min() > 0.99
    assert cos(alone_a[0], alone_b[0], dim=-1).mean() < 0.99   # another prompt, same Z: other slots
    assert cos(alone_a[0], base[0], dim=-1).mean() < 0.99      # prompt present vs absent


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


def test_paper_defaults(tok):
    """The defaults are the paper's: whole backbone trainable (input embedding included), slots handed over
    raw. `train_embedding=False` freezes only the embedding."""
    import inspect
    sig = inspect.signature(Compressor.__init__).parameters
    assert sig["readout"].default == "raw" and sig["lora"].default is None and sig["train_embedding"].default is True
    c = Compressor(MODEL, K=8)
    trainable = [p for p in c.parameters() if p.requires_grad]
    assert c.readout == "raw" and all(p.dtype == torch.float32 for p in trainable)
    n_all = sum(p.numel() for p in c.backbone.parameters())
    assert c.embed.weight.requires_grad and sum(p.numel() for p in c.backbone.parameters() if p.requires_grad) == n_all
    qi, qm = questions(tok, ["Who wrote Hamlet?"])
    M = c(qi, qm, rand_z(1, 2, 40, 1024, float(c.target_norm)))  # two senders so sep is used
    assert float(M.norm(dim=-1).mean()) > 5 * float(c.target_norm)   # raw: hidden-state scale, not embedding scale
    M.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
    assert c.embed.weight.grad.abs().sum() > 0                       # the question's embedding rows get gradient
    del c, M, trainable
    gc.collect()
    torch.cuda.empty_cache()
    f = Compressor(MODEL, K=8, train_embedding=False)
    assert not f.embed.weight.requires_grad and sum(p.numel() for p in f.parameters() if p.requires_grad) > 0.4e9
    del f
    gc.collect()
    torch.cuda.empty_cache()


def test_readout_mix(tok):
    """readout 'mix': every slot is softmax(h E^T) E, a convex mix of input embeddings; gradient reaches
    the trainable tensors; a hidden state that puts all its mass on one token reads out as that token."""
    torch.manual_seed(0)
    c = Compressor(MODEL, K=8, lora={}, readout="mix")
    qi, qm = questions(tok, ["Who wrote Hamlet?", "Where is Lyon?"])
    M = c(qi, qm, rand_z(2, 1, 40, 1024, float(c.target_norm), seed=3))
    E = c.embed.weight.float()
    assert M.shape == (2, 8, 1024) and M.dtype == torch.float32 and torch.isfinite(M).all()
    assert float(M.norm(dim=-1).max()) <= float(E.norm(dim=1).max()) + 1e-3
    (M * torch.randn_like(M)).sum().backward()
    grads = {n: p.grad for n, p in c.named_parameters() if p.requires_grad}
    assert grads["slots"].abs().sum() > 0
    assert sum(float(g.abs().sum()) for n, g in grads.items() if "lora_B" in n) > 0
    ids = torch.tensor([[1000, 2000, 3000]], device="cuda")
    with torch.no_grad():
        out = c.read_out(200.0 * E[ids])  # a large multiple of e_t makes token t win the softmax
    assert torch.nn.functional.cosine_similarity(out, E[ids], dim=-1).min() > 0.99
    with pytest.raises(ValueError):
        Compressor(MODEL, K=8, lora={}, readout="nope")
    del c
    gc.collect()


def test_readout_raw(tok):
    """readout 'raw' (the paper as drawn): the slots are the last hidden states themselves, no W and no
    rescale, so they keep the hidden-state scale; gradient reaches the trainable tensors."""
    torch.manual_seed(0)
    c = Compressor(MODEL, K=8, lora={}, readout="raw")
    h = torch.randn(2, 8, 1024, device="cuda")
    assert torch.equal(c.read_out(h), h.float())
    qi, qm = questions(tok, ["Who wrote Hamlet?", "Where is Lyon?"])
    z = rand_z(2, 1, 40, 1024, float(c.target_norm), seed=5)
    M = c(qi, qm, z)
    assert M.shape == (2, 8, 1024) and M.dtype == torch.float32 and torch.isfinite(M).all()
    c.readout = "realign"
    with torch.no_grad():
        R = c(qi, qm, z)
    c.readout = "raw"
    assert float(M.norm(dim=-1).mean()) > 5 * float(c.target_norm)      # not rescaled to the embedding norm
    cos = torch.nn.functional.cosine_similarity(M.detach(), R, dim=-1)
    assert cos.min() > 0.98                                             # same direction as realign (W = I, tied)
    (M * torch.randn_like(M)).sum().backward()
    grads = {n: p.grad for n, p in c.named_parameters() if p.requires_grad}
    assert grads["slots"].abs().sum() > 0
    assert sum(float(g.abs().sum()) for n, g in grads.items() if "lora_B" in n) > 0
    del c
    gc.collect()


def test_readout_linear(tok):
    """readout 'linear': M = (h - mu_h) A + mu_y from a fitted map; gradient reaches the trainable tensors."""
    torch.manual_seed(0)
    d = 1024
    m = dict(A=0.01 * torch.eye(d), mu_h=torch.full((d,), 0.5), mu_y=torch.full((d,), -0.25))
    c = Compressor(MODEL, K=8, lora={}, readout="linear", readout_map=m)
    h = torch.randn(2, 8, d, device="cuda")
    assert torch.allclose(c.read_out(h), (h - 0.5) * 0.01 - 0.25, atol=1e-3)  # GPU matmuls are TF32 in the container
    qi, qm = questions(tok, ["Who wrote Hamlet?", "Where is Lyon?"])
    M = c(qi, qm, rand_z(2, 1, 40, d, float(c.target_norm), seed=4))
    assert M.shape == (2, 8, d) and M.dtype == torch.float32 and torch.isfinite(M).all()
    (M * torch.randn_like(M)).sum().backward()
    grads = {n: p.grad for n, p in c.named_parameters() if p.requires_grad}
    assert grads["slots"].abs().sum() > 0
    assert sum(float(g.abs().sum()) for n, g in grads.items() if "lora_B" in n) > 0
    assert not any(n.startswith("lin_") for n in c.trainable_state())
    with pytest.raises(ValueError):
        Compressor(MODEL, K=8, lora={}, readout="linear")
    del c
    gc.collect()

