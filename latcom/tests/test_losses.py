"""Losses on Qwen3-0.6B-Base: a LoRA compressor feeding a frozen stub receiver, random trajectories."""
import math

import pytest
import torch
from transformers import AutoTokenizer

from latcom.compressor import Compressor
from latcom.losses import js_divergence, latcom_loss, negative_shifts, raw_prefix, weight, wrong_index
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


def test_negative_shifts_and_weight():
    assert negative_shifts(8, 1) == [1] and negative_shifts(8, 3) == [1, 2, 3] and negative_shifts(2, 5) == [1]
    torch.manual_seed(0)
    s = negative_shifts(16, 4, sample=True)
    assert len(set(s)) == 4 and all(1 <= k <= 15 for k in s)          # distinct, never the row itself
    assert weight(123.0, 0.5, 1.0) == 0.5                             # a number is a fixed weight
    assert abs(weight(0.0, [0.01, 0.5], 1.0) - 0.01) < 1e-9           # Interlat's rule: lo at loss 0 ...
    assert abs(weight(0.5, [0.01, 0.5], 1.0) - 0.255) < 1e-9          # ... linear in loss / ref ...
    assert abs(weight(9.0, [0.01, 0.5], 1.0) - 0.5) < 1e-9            # ... capped at hi


def test_several_negatives_and_dynamic_weights(recv, tok):
    """n_neg = 3: one pass on 4 B rows, the contrast averages each row's valid negatives; ranges give
    Interlat-style weights; n_neg = 1 with fixed weights is the old loss."""
    torch.manual_seed(0)
    comp = Compressor(MODEL, K=16, lora={}, readout="realign")
    batch = make_batch(tok, 4, float(comp.target_norm), ids=[0, 1, 2, 2])
    with torch.no_grad():
        one = latcom_loss(comp, recv, batch)
        out = latcom_loss(comp, recv, batch, n_neg=3, lam_con=[0.01, 0.5], lam_align=[0.01, 0.2])
    assert out["J_wrong"].shape == (3, 4) and one["J_wrong"].shape == (1, 4)
    assert out["n_pairs"] == 10                                       # 12 pairs minus the two same-id ones
    assert torch.allclose(out["J_right"], one["J_right"], atol=0.1)   # same right arm, up to bf16 batch noise
    sp = torch.nn.functional.softplus(out["J_right"][None] - out["J_wrong"] + 0.57)
    valid = torch.tensor([[True, True, True, False], [True, True, True, True], [True, True, False, True]]).cuda()
    ref = ((sp * valid).sum(0) / valid.sum(0)).mean()
    assert torch.allclose(out["contrast"], ref, atol=1e-5)
    assert 0.01 <= out["lam_con"] <= 0.5 and 0.01 <= out["lam_align"] <= 0.2
    assert torch.allclose(out["total"], out["task"] + out["lam_con"] * out["contrast"] + out["lam_align"] * out["align"])
    assert one["lam_con"] == 0.5 and one["lam_align"] == 0.2


def test_terms_and_grads(recv, tok):
    torch.manual_seed(0)
    comp = Compressor(MODEL, K=16, lora={}, readout="realign")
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


def test_relay_prompt_latent(recv, tok):
    """With sender_ids every term runs on [E(prompt), Z] per sender: the teacher prefix of a row is, per
    sender, its prompt embeddings followed by its latent steps; the terms are finite, gradients flow."""
    torch.manual_seed(0)
    comp = Compressor(MODEL, K=16, lora={}, readout="realign")
    batch = make_batch(tok, 4, float(comp.target_norm), N=2)
    texts = ["The message names apple.", "It says river here.", "candle", "The word is violin, a string instrument."]
    one = [torch.tensor(tok(t, add_special_tokens=False).input_ids).cuda() for t in texts]
    batch["sender_ids"] = [[one[b], one[(b + 1) % 4]] for b in range(4)]   # two senders per row
    raw = raw_prefix(batch["Z"], None, batch["sender_ids"], comp.embed_ids)
    assert [len(r) for r in raw] == [len(s[0]) + 40 + len(s[1]) + 40 for s in batch["sender_ids"]]
    n0 = len(batch["sender_ids"][1][0])
    assert torch.equal(raw[1][:n0], comp.embed_ids(batch["sender_ids"][1][0]))
    assert torch.equal(raw[1][n0:n0 + 40], batch["Z"][1, 0].float())
    assert torch.equal(raw[1][-40:], batch["Z"][1, 1].float())
    assert raw_prefix(batch["Z"]).shape == (4, 80, 1024)   # default: latent steps only
    with torch.no_grad():
        latent_only = latcom_loss(comp, recv, {k: v for k, v in batch.items() if k != "sender_ids"})
    out = latcom_loss(comp, recv, batch)
    for k in ("total", "task", "contrast", "align", "js", "anchor", "gap"):
        assert out[k].dim() == 0 and torch.isfinite(out[k]), k
    assert abs(float(out["task"].detach()) - float(latent_only["task"])) > 1e-3   # the prompts reach the slots
    out["total"].backward()
    g = {n: p.grad for n, p in comp.named_parameters() if p.requires_grad}
    assert all(v is not None and torch.isfinite(v).all() for v in g.values())
    assert g["slots"].abs().sum() > 0 and sum(float(v.abs().sum()) for n, v in g.items() if "lora_B" in n) > 0


def test_overfit_content(recv, tok):
    """Target depends only on which of 8 fixed random Z a row gets: the compressor must carry it."""
    torch.manual_seed(0)
    comp = Compressor(MODEL, K=8, lora={}, readout="realign")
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
