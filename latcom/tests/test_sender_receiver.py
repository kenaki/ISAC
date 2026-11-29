"""Sender rollout and frozen receiver on Qwen3-0.6B-Base; chunk 4's losses run against the real Receiver."""
import pytest
import torch

from latcom import data_qa, lmas
from latcom.compressor import Compressor
from latcom.losses import latcom_loss
from latcom.receiver import Receiver
from latcom.sender import rollout

MODEL = "Qwen/Qwen3-0.6B-Base"
EX = [  # three sender inputs of different lengths, so batch 3 has real left padding
    ("Who wrote the novel the 1962 film was based on?",
     [{"title": "To Kill a Mockingbird (film)", "text": "To Kill a Mockingbird is a 1962 American drama film "
       "based on the novel of the same name."},
      {"title": "To Kill a Mockingbird", "text": "To Kill a Mockingbird is a novel by Harper Lee published in "
       "1960. It was immediately successful, winning the Pulitzer Prize, and has become a classic of modern "
       "American literature."}]),
    ("Which river flows through the city where the band formed?",
     [{"title": "Lyon", "text": "Lyon is a city in France at the confluence of the Rhône and the Saône."}]),
    ("In which year was the director of Alien born?",
     [{"title": "Alien (film)", "text": "Alien is a 1979 science fiction horror film directed by Ridley Scott."},
      {"title": "Ridley Scott", "text": "Sir Ridley Scott (born 30 November 1937) is an English film director "
       "and producer. Following his commercial breakthrough with Alien, he directed Blade Runner."}]),
]
QS = [q for q, _ in EX]
TARGETS = ["Reasoning: The film is based on Harper Lee's novel.\nAnswer: Harper Lee",
           "Reasoning: Lyon lies on the Rhône.\nAnswer: Rhône",
           "Reasoning: Ridley Scott was born in 1937.\nAnswer: 1937"]


@pytest.fixture(scope="module")
def wrapper():
    w, _ = lmas.load_wrapper(MODEL)
    return w


@pytest.fixture(scope="module")
def recv(wrapper):
    return Receiver(wrapper)


def sender_prompts():
    return [data_qa.sender_messages(q, p) for q, p in EX]


def test_rollout_shape_and_scale(wrapper):
    Z = rollout(wrapper, sender_prompts(), steps=40)
    assert Z.shape == (3, 40, 1024) and torch.isfinite(Z.float()).all()
    _, norm = wrapper._ensure_latent_realign_matrix(wrapper.model, wrapper.device, wrapper.args)
    assert torch.allclose(Z.float().norm(dim=-1), norm.float().expand(3, 40), rtol=2e-2)


def _batch_err(wrapper):
    """Batch 3 (left padded) vs batch 1: row-wise relative error over all 40 vectors and at step 1."""
    p = sender_prompts()
    three = rollout(wrapper, p).float()
    one = torch.cat([rollout(wrapper, [x]) for x in p]).float()
    rel = (three - one).flatten(1).norm(dim=1) / one.flatten(1).norm(dim=1)
    first = (three[:, 0] - one[:, 0]).norm(dim=-1) / one[:, 0].norm(dim=-1)
    return float(rel.max()), float(first.max())


def test_rollout_batch_invariant(wrapper):
    """Measured on these 3 prompts (0.6B): fp32 step 1 <= 1.1e-3, all 40 steps <= 1.7e-2; bf16 step 1 <= 3.0e-2,
    all 40 steps <= 7.9e-2 (bs1 repeated is bit-exact, so this is batch-shape kernel noise compounding through
    40 fed-back steps). The fp32 check is the 1e-2 correctness test; bf16 (what runs) gets a looser bound
    that a padding bug (rel. error ~0.6 in chunk 0) still fails."""
    rel, first = _batch_err(wrapper)
    print(f"rollout bs3 vs bs1 max rel. error, bf16: all steps {rel:.4f}, step 1 {first:.4f}")
    assert first < 0.05 and rel < 0.15
    w32, _ = lmas.load_wrapper(MODEL)
    w32.model.float()
    rel, first = _batch_err(w32)
    print(f"rollout bs3 vs bs1 max rel. error, fp32: all steps {rel:.4f}, step 1 {first:.4f}")
    del w32
    assert first < 1e-2 and rel < 5e-2


def test_loss_matches_hf_labels(recv):
    """Batch 1: equal to the model's own labels= loss. Batch 3 (left padded): equal to batch 1 within bf16
    noise. Measured on these rows: bf16 batch 3 vs batch 1 differs by up to 0.03 nats; the same comparison
    with the model in fp32 differs by < 1e-3, so the gap is kernel noise, not the layout."""
    J3 = recv.loss(None, QS, TARGETS)
    for b in range(3):
        J = recv.loss(None, QS[b:b + 1], TARGETS[b:b + 1])
        p, t = recv.prompt_ids(QS[b]), recv._ids(TARGETS[b])
        ids = torch.cat([p, t])[None]
        labels = ids.clone()
        labels[:, :len(p)] = -100
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref = recv.model(input_ids=ids, labels=labels).loss.float()
        assert abs(float(J[0]) - float(ref)) < 1e-3, (float(J[0]), float(ref))
        assert abs(float(J3[b]) - float(ref)) < 6e-2, (float(J3[b]), float(ref))


def test_target_ids_independent_of_prefix(recv):
    d = recv.model.config.hidden_size
    outs = [recv.token_logprobs(None if P == 0 else torch.randn(3, P, d, device="cuda") * 0.03, QS, TARGETS)
            for P in (0, 40, 64)]
    for _, mask, ids in outs[1:]:
        assert torch.equal(mask, outs[0][1]) and torch.equal(ids, outs[0][2])
    assert outs[0][0].dtype == torch.float32 and outs[0][0].shape[-1] == recv.model.config.vocab_size


def test_grad_reaches_prefix_only(recv):
    d = recv.model.config.hidden_size
    prefix = (torch.randn(2, 8, d, device="cuda") * 0.03).requires_grad_(True)
    recv.loss(prefix, QS[:2], TARGETS[:2]).sum().backward()
    assert prefix.grad is not None and torch.isfinite(prefix.grad).all() and prefix.grad.abs().sum() > 0
    assert all(p.grad is None and not p.requires_grad for p in recv.model.parameters())


def test_generate_matches_input_ids_path(wrapper, recv):
    """prefix=None through inputs_embeds gives the same greedy text as the wrapper's input_ids path."""
    got = recv.generate(None, QS[:2], max_new_tokens=24)
    _, ids, mask, _ = wrapper.prepare_chat_batch([data_qa.receiver_messages(q) for q in QS[:2]])
    ref, _ = wrapper.generate_text_batch(ids, mask, max_new_tokens=24)
    assert got == ref


def test_latcom_loss_with_real_receiver(wrapper, recv):
    """Chunk 4's loss on a 0.6B LoRA compressor and this Receiver, with real sender trajectories."""
    torch.manual_seed(0)
    comp = Compressor(MODEL, K=16, lora={}, readout="realign")
    Z = rollout(wrapper, sender_prompts())[:, None]  # [3, 1, 40, d]
    enc = wrapper.tokenizer(QS, padding=True, return_tensors="pt")
    batch = dict(question_ids=enc.input_ids.cuda(), question_mask=enc.attention_mask.cuda(), Z=Z,
                 sender_mask=None, questions=QS, targets=TARGETS, ids=[0, 1, 2])
    out = latcom_loss(comp, recv, batch)
    for k in ("total", "task", "contrast", "align", "js", "anchor", "gap"):
        assert out[k].dim() == 0 and torch.isfinite(out[k]), k
    assert out["n_pairs"] == 3 and out["total"].dtype == torch.float32
    out["total"].backward()
    # one sender: the separator is never placed, so it alone has no gradient
    g = {n: p.grad for n, p in comp.named_parameters() if p.requires_grad and n != "sep"}
    assert all(v is not None and torch.isfinite(v).all() for v in g.values())
    assert g["slots"].abs().sum() > 0 and sum(float(v.abs().sum()) for n, v in g.items() if "lora_B" in n) > 0
    assert all(p.grad is None for p in recv.model.parameters())


def test_receiver_on_another_device(wrapper, recv):
    """`receiver_device`: the frozen receiver may sit on another device than the compressor. The loss is the
    same up to precision and the gradient still reaches the compressor. The CPU stands in for a second GPU."""
    torch.manual_seed(0)
    comp = Compressor(MODEL, K=16, lora={}, readout="realign")              # on cuda
    Z = rollout(wrapper, sender_prompts())[:, None]
    enc = wrapper.tokenizer(QS, padding=True, return_tensors="pt")
    batch = dict(question_ids=enc.input_ids.cuda(), question_mask=enc.attention_mask.cuda(), Z=Z,
                 sender_mask=None, questions=QS, targets=TARGETS, ids=[0, 1, 2])
    with torch.no_grad():
        same = latcom_loss(comp, recv, batch)
    w_cpu, _ = lmas.load_wrapper(MODEL, device="cpu")
    w_cpu.model.float()                                                    # bf16 on the CPU is slow
    out = latcom_loss(comp, Receiver(w_cpu), batch)
    assert out["total"].device.type == "cpu" and out["J_right"].device.type == "cpu"
    for k in ("task", "contrast", "js"):
        assert abs(float(out[k]) - float(same[k])) < 0.1, (k, float(out[k]), float(same[k]))
    assert abs(float(out["anchor"]) - float(same["anchor"])) < 1e-3        # computed on the compressor's device
    out["total"].backward()
    g = {n: p.grad for n, p in comp.named_parameters() if p.requires_grad and n != "sep"}
    assert all(v is not None and v.device.type == "cuda" and torch.isfinite(v).all() for v in g.values())
    assert g["slots"].abs().sum() > 0 and sum(float(v.abs().sum()) for n, v in g.items() if "lora_B" in n) > 0
