"""Trainer pieces without models: LR schedule, gradient accumulation divides the total loss once."""
import math

import torch

from latcom.train import LOSS_KEYS, lr_lambda, train_step


def test_lr_schedule():
    total, f = 468, lr_lambda(468, 0.05)
    warm = math.ceil(0.05 * total)  # 24
    assert abs(f(0) - 1 / warm) < 1e-9 and abs(f(warm - 1) - 1.0) < 1e-9
    assert all(f(s) < f(s + 1) for s in range(warm - 1))                  # rising warm-up
    assert all(f(s) >= f(s + 1) for s in range(warm, total))              # cosine decay
    assert abs(f(warm) - 1.0) < 1e-9 and f(total) < 1e-9                  # peak, then 0 at the end
    mid = warm + (total - warm) // 2
    assert abs(f(mid) - 0.5) < 0.01


def test_lr_schedule_in_optimizer():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(20, 0.05))
    lrs = []
    for _ in range(20):
        lrs.append(sched.get_last_lr()[0])
        opt.step()
        sched.step()
    assert abs(lrs[0] - 1e-4) < 1e-12  # warm-up = ceil(0.05 * 20) = 1 step, so step 1 runs at the peak
    assert lrs[-1] < lrs[1] and lrs[-1] > 0


def _fake_loss(model, receiver, mb, **kw):
    """total = task + 0.5 contrast + 0.2 align, each a function of the model's weight."""
    w, x = model, mb
    task = (w * x).sum() ** 2
    contrast = (w - x).pow(2).sum()
    align = w.abs().sum()
    total = task + 0.5 * contrast + 0.2 * align
    return dict(total=total, task=task, contrast=contrast, align=align, js=align, anchor=align,
                gap=torch.tensor(0.0))


def test_accumulation_divides_once():
    torch.manual_seed(0)
    mbs = [torch.randn(5) for _ in range(4)]
    w = torch.nn.Parameter(torch.randn(5))
    logs = train_step(w, None, mbs, {}, loss_fn=_fake_loss)
    g_acc = w.grad.clone()

    w.grad = None
    ref = sum(_fake_loss(w, None, x)["total"] for x in mbs) / len(mbs)   # mean over micro-batches
    ref.backward()
    assert torch.allclose(g_acc, w.grad, atol=1e-6)
    # logged terms are micro-batch means, not sums and not divided again
    assert abs(logs["total"] - float(ref)) < 1e-4
    assert set(logs) == set(LOSS_KEYS)
