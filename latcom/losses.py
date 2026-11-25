"""Stage 1 losses (LatCom): task, contrast and alignment terms.

Receiver interface these functions need (chunk 3's `Receiver` implements it; the test stub matches it):

    receiver.token_logprobs(prefix, questions, targets) -> (logp, mask, ids)
        prefix:    Tensor[B, P, d] at input-embedding scale (any float dtype), or None. Placed before the
                   receiver's prompt; gradient must flow back to it. Receiver weights are frozen
                   (requires_grad=False).
        questions: list[str] of length B; targets: list[str] of length B.
        logp:      Tensor[B, T, V] fp32, log_softmax over the full vocabulary of the logits that predict
                   target token t (computed at target positions only). T = longest target in the batch.
        mask:      Tensor[B, T] bool, True at real target tokens.
        ids:       Tensor[B, T] long, the target token ids (any value where mask is False).
        The target tokenisation must not depend on the prefix, so index t means the same token for a
        Z prefix and an M prefix on the same targets.
    receiver.loss(prefix, questions, targets) -> Tensor[B] fp32
        Mean cross-entropy over target tokens (the paper's J); equals j_from_logprobs(*token_logprobs(...)).

Terms (one compressor pass and one receiver pass on 2B rows: right then wrong):
    task     = mean_b J(M)
    contrast = mean over valid pairs of softplus((J(M) - J(M-) + delta) / tau),
               M- = C(q, Z-), Z- = the batch rolled by one; pairs with the same id are skipped
    align    = mean_b [ mean_t JS(P_t(Z) || P_t(M)) ] + alpha * mean_b ||mean_k M - mean Z||^2
               (P_t(Z): the receiver reading the raw trajectory as prefix, under no_grad)
    total    = task + lam_con * contrast + lam_align * align
"""
import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def j_from_logprobs(logp, mask, ids):
    """Mean CE over target tokens per row: Tensor[B] fp32."""
    tok = logp.gather(-1, ids.clamp_min(0).unsqueeze(-1)).squeeze(-1).float()
    m = mask.float()
    return -(tok * m).sum(1) / m.sum(1).clamp_min(1)


def _js(lp, lq):
    lp, lq = lp.float(), lq.float()
    lm = torch.logaddexp(lp, lq) - math.log(2)
    return 0.5 * (lp.exp() * (lp - lm)).sum(-1) + 0.5 * (lq.exp() * (lq - lm)).sum(-1)


def js_divergence(logp, logq, mask, chunk=16):
    """Per-row mean over target positions of JS(P_t || Q_t), fp32, full vocab, chunked over T and
    recomputed in backward so the [B, T, V] temporaries are not all kept. Returns Tensor[B]."""
    with torch.autocast("cuda", enabled=False):
        js = torch.cat([checkpoint(_js, logp[:, s:s + chunk], logq[:, s:s + chunk], use_reentrant=False)
                        for s in range(0, logp.shape[1], chunk)], 1)
    m = mask.float()
    return (js * m).sum(1) / m.sum(1).clamp_min(1)


def wrong_index(B, ids=None, shift=1, device=None):
    """Index of the negative for each row (batch rolled by `shift`) and which pairs are valid."""
    idx = torch.roll(torch.arange(B, device=device), shift)
    if ids is None:
        valid = torch.ones(B, dtype=torch.bool, device=device)
    else:
        valid = torch.tensor([ids[i] != ids[j] for i, j in enumerate(idx.tolist())], device=device)
    return idx, valid


def raw_prefix(Z, sender_mask=None):
    """Z [B, N, m, d] -> the receiver prefix [B, N*m, d] of the raw trajectories."""
    if sender_mask is not None and not bool(sender_mask.all()):
        raise NotImplementedError("raw-Z prefix with absent senders needs a receiver prefix mask")
    return Z.flatten(1, 2)


def latcom_loss(compressor, receiver, batch, *, delta=0.57, tau=1.0, alpha=0.3, lam_con=0.5,
                lam_align=0.2):
    """batch: question_ids, question_mask [B, Lq] (compressor's tokenisation of the question),
    Z [B, N, m, d], sender_mask [B, N] or None, questions, targets (list[str]), ids (list or None).
    Returns a dict: total (with grad), task, contrast, align, js, anchor (tensors, with grad) and
    gap, J_right [B], J_wrong [B], n_pairs (detached, for logging). Gap = J(M-) - J(M); > 0 means
    the right trajectory helps."""
    qi, qm, Z = batch["question_ids"], batch["question_mask"], batch["Z"]
    sm = batch.get("sender_mask")
    if sm is None:
        sm = torch.ones(Z.shape[:2], dtype=torch.bool, device=Z.device)
    questions, targets = list(batch["questions"]), list(batch["targets"])
    B = Z.shape[0]
    idx, valid = wrong_index(B, batch.get("ids"), device=Z.device)

    # one compressor pass on [right; wrong]: same question, other example's trajectory
    M_all = compressor(torch.cat([qi, qi]), torch.cat([qm, qm]), torch.cat([Z, Z[idx]]),
                       torch.cat([sm, sm[idx]]))
    M = M_all[:B]
    logp, mask, ids = receiver.token_logprobs(M_all, questions * 2, targets * 2)
    J = j_from_logprobs(logp, mask, ids)
    J_right, J_wrong = J[:B], J[B:]

    task = J_right.mean()
    vf = valid.float()
    n_pairs = vf.sum()
    contrast = (F.softplus((J_right - J_wrong + delta) / tau) * vf).sum() / n_pairs.clamp_min(1)

    with torch.no_grad():
        logp_z, mask_z, _ = receiver.token_logprobs(raw_prefix(Z, sm), questions, targets)
    js = js_divergence(logp_z, logp[:B], mask[:B] & mask_z).mean()
    smf = sm.float()
    z_mean = (Z.float() * smf[:, :, None, None]).sum((1, 2)) / (smf.sum(1, keepdim=True) * Z.shape[2])
    anchor = (M.mean(1) - z_mean).pow(2).sum(-1).mean()
    align = js + alpha * anchor

    total = task + lam_con * contrast + lam_align * align
    with torch.no_grad():
        gap = ((J_wrong - J_right) * vf).sum() / n_pairs.clamp_min(1)
    return dict(total=total, task=task, contrast=contrast, align=align, js=js, anchor=anchor,
                gap=gap, J_right=J_right.detach(), J_wrong=J_wrong.detach(), n_pairs=n_pairs)
