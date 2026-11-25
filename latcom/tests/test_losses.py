"""Losses on Qwen3-0.6B-Base: a LoRA compressor feeding a frozen stub receiver, random trajectories."""
import math

import pytest
import torch
from transformers import AutoTokenizer

from latcom.compressor import Compressor
from latcom.losses import js_divergence, latcom_loss, wrong_index
from latcom.tests.stub_receiver import StubReceiver

MODEL = "Qwen/Qwen3-0.6B-Base"
WORDS = ["apple", "river", "candle", "violin", "glacier", "pepper", "falcon", "marble"]


@pytest.fixture(scope="module")
def recv():
    return StubReceiver(MODEL)


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(MODEL)


def make_batch(tok, n, norm, N=1, m=40, d=1024, seed=0, ids=None):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, N, m, d, generator=g)
    qs = ["Which word does the message name?"] * n
    enc = tok(qs, padding=True, return_tensors="pt")
    return dict(question_ids=enc.input_ids.cuda(), question_mask=enc.attention_mask.cuda(),
                Z=(z / z.norm(dim=-1, keepdim=True) * norm).cuda(), sender_mask=None,
                questions=qs, targets=WORDS[:n], ids=list(range(n)) if ids is None else ids)


def test_stub_loss_matches_hf_labels(recv):
    q, t = ["Who wrote Hamlet?", "Where is Lyon?"], ["William Shakespeare", "In France"]
    J = recv.loss(None, q, t)
    for b in range(2):
        p = recv._ids(f"Question: {q[b]}\nAnswer:")
        tt = recv._ids(" " + t[b])
        ids = torch.cat([p, tt])[None]
        labels = ids.clone()
        labels[:, :len(p)] = -100
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref = recv.model(input_ids=ids, labels=labels).loss.float()
        assert abs(float(J[b]) - float(ref)) < 2e-2


def test_js_divergence():
    lp = torch.log_softmax(torch.randn(2, 5, 50), -1)
    lq = torch.log_softmax(torch.randn(2, 5, 50), -1)
    mask = torch.ones(2, 5, dtype=torch.bool)
    assert js_divergence(lp, lp, mask).abs().max() < 1e-6
    assert torch.allclose(js_divergence(lp, lq, mask), js_divergence(lq, lp, mask), atol=1e-6)
    assert (js_divergence(lp, lq, mask) <= math.log(2)).all()
    mask[:, 3:] = False
    lq2 = lq.clone()
    lq2[:, 3:] = lp[:, 3:]  # masked positions do not count
    assert torch.allclose(js_divergence(lp, lq, mask), js_divergence(lp, lq2, mask))


def test_wrong_index_skips_same_id():
    idx, valid = wrong_index(4, ids=[0, 1, 2, 2])
    assert idx.tolist() == [3, 0, 1, 2] and valid.tolist() == [True, True, True, False]


def test_terms_and_grads(recv, tok):
    torch.manual_seed(0)
    comp = Compressor(MODEL, K=16, lora={})
    batch = make_batch(tok, 4, float(comp.target_norm), N=2, ids=[0, 1, 2, 2])
    out = latcom_loss(comp, recv, batch)
    for k in ("total", "task", "contrast", "align", "js", "anchor", "gap"):
        assert out[k].dim() == 0 and torch.isfinite(out[k]), k
    assert out["n_pairs"] == 3 and out["J_right"].shape == (4,)
    assert out["total"].dtype == torch.float32
    assert torch.allclose(out["total"], out["task"] + 0.5 * out["contrast"] + 0.2 * out["align"])
    out["total"].backward()
    g = {n: p.grad for n, p in comp.named_parameters() if p.requires_grad}
    assert all(v is not None and torch.isfinite(v).all() for v in g.values())
    assert g["slots"].abs().sum() > 0 and sum(float(v.abs().sum()) for n, v in g.items() if "lora_B" in n) > 0
    assert all(p.grad is None for p in recv.model.parameters())


def test_overfit_content(recv, tok):
    """Target depends only on which of 8 fixed random Z a row gets: the compressor must carry it."""
    torch.manual_seed(0)
    comp = Compressor(MODEL, K=8, lora={})
    batch = make_batch(tok, 8, float(comp.target_norm), seed=3)
    opt = torch.optim.AdamW([p for p in comp.parameters() if p.requires_grad], lr=1e-4,  # Decision 13
                            betas=(0.9, 0.95), weight_decay=0.01)
    hist = []
    for step in range(100):
        out = latcom_loss(comp, recv, batch)
        opt.zero_grad(set_to_none=True)
        out["total"].backward()
        torch.nn.utils.clip_grad_norm_([p for p in comp.parameters() if p.requires_grad], 1.0)
        opt.step()
        hist.append((float(out["task"]), float(out["gap"]), float(out["contrast"]), float(out["align"])))
        if step % 10 == 0 or step == 99:
            print(f"step {step:3d} task {hist[-1][0]:.3f} gap {hist[-1][1]:+.3f} "
                  f"contrast {hist[-1][2]:.3f} align {hist[-1][3]:.3f}")
    with torch.no_grad():
        final = latcom_loss(comp, recv, batch)
    print(f"final task {float(final['task']):.3f} gap {float(final['gap']):+.3f} (start task {hist[0][0]:.3f} "
          f"gap {hist[0][1]:+.3f})")
    assert float(final["task"]) < 0.5 * hist[0][0]
    assert float(final["gap"]) > 0.5
