"""Stage 1 losses (LatCom Sec. 3.2): task, contrast and alignment terms.

Receiver interface these functions need (`Receiver` implements it; the test stub matches it):

    receiver.token_logprobs(prefix, questions, targets) -> (logp, mask, ids)
        prefix:    Tensor[B, P, d] (any float dtype), a list of B tensors [P_b, d], or None. Placed before the
                   receiver's prompt; gradient must flow back to it. Receiver weights are frozen.
        questions: list[str] of length B; targets: list[str] of length B.
        logp:      Tensor[B, T, V] fp32, log_softmax over the full vocabulary of the logits that predict
                   target token t (computed at target positions only). T = longest target in the batch.
        mask:      Tensor[B, T] bool, True at real target tokens.
        ids:       Tensor[B, T] long, the target token ids (any value where mask is False).
        The target tokenisation must not depend on the prefix, so index t means the same token for a
        Z prefix and an M prefix on the same targets.
    receiver.loss(prefix, questions, targets) -> Tensor[B] fp32
        Mean cross-entropy over target tokens (the paper's J, Eq. 7).

Terms (one compressor pass and one receiver pass on (1 + n_neg) B rows: right, then each set of negatives):
    task     = mean_b J(M)                                                              (Eq. 8)
    contrast = mean_b mean over the row's negatives of softplus((J(M) - J(M-) + delta) / tau)   (Eq. 9)
               M- = C(q, Z-), Z- = another row's trajectory in the batch (same-id pairs are skipped)
    align    = mean_b [ mean_t JS(P_t(Z) || P_t(M)) ] + alpha * mean_b ||mean_k M - mean Z||^2    (Eq. 11)
               (P_t(Z): the receiver reading the raw trajectory as prefix, under no_grad)
    total    = task + lam_con * contrast + lam_align * align                            (Eq. 12)

Loss weights (Table 6: "dynamically adjusted in [0.01, 0.5]" and "[0.01, 0.2]", rule not given). A number is a
fixed weight. A pair [lo, hi] uses the rule of Interlat's released code (`adjust_weights_dynamically`, whose
contrast range is the same [0.01, 0.5]): weight = lo + clip(loss / ref, 0, 1) * (hi - lo), with the loss
detached, so a term weighs more while it is large. `ref` is the loss value that counts as "full size".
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


def negative_shifts(B, n_neg=1, sample=False):
    """n_neg distinct batch shifts in 1..B-1. Each shift pairs every row with one other row, so n_neg shifts
    give every row n_neg different in-batch negatives. sample=False: shifts 1..n_neg."""
    n = max(0, min(n_neg, B - 1))
    if not sample:
        return list(range(1, n + 1))
    return (torch.randperm(B - 1)[:n] + 1).tolist()


def weight(loss, spec, ref):
    """A fixed weight (spec a number) or Interlat's dynamic rule on a range (spec [lo, hi])."""
    if not isinstance(spec, (list, tuple)):
        return float(spec)
    lo, hi = spec
    return lo + max(0.0, min(1.0, float(loss) / ref)) * (hi - lo)


def raw_prefix(Z, sender_mask=None, sender_ids=None, embed=None):
    """The receiver prefix of the raw (uncompressed) hand-off. Z [B, N, m, d] -> Tensor [B, N*m, d], the
    latent steps only. With sender_ids (per row, per sender: prompt token ids) -> a list of B tensors
    [L_b, d]: each sender's prompt embeddings `embed(ids)` followed by its latent steps, which is what
    LatentMAS relays as hidden embeddings (not LatCom; `relay: prompt+latent`)."""
    if sender_mask is not None and not bool(sender_mask.all()):
        raise NotImplementedError("raw-Z prefix with absent senders needs a receiver prefix mask")
    if sender_ids is None:
        return Z.flatten(1, 2)
    return [torch.cat([p for n in range(Z.shape[1]) for p in (embed(sender_ids[b][n]).float(), Z[b, n].float())])
            for b in range(Z.shape[0])]


def latcom_loss(compressor, receiver, batch, *, delta=0.57, tau=1.0, alpha=0.3, lam_con=0.5, lam_align=0.2,
                lam_con_ref=None, lam_align_ref=math.log(2), n_neg=1, sample_neg=False):
    """batch: question_ids, question_mask [B, Lq] (compressor's tokenisation of the question),
    Z [B, N, m, d], sender_mask [B, N] or None, questions, targets (list[str]), ids (list or None),
    optionally sender_ids (relay prompt+latent, not LatCom).
    lam_con / lam_align: a number or a [lo, hi] range (module docstring); lam_con_ref defaults to
    softplus(delta / tau), the contrast value when right and wrong slots score the same.
    Returns a dict: total (with grad), task, contrast, align, js, anchor (tensors, with grad), lam_con,
    lam_align (floats) and gap, J_right [B], J_wrong [n, B], n_pairs (detached, for logging).
    Gap = J(M-) - J(M) over valid pairs; > 0 means the right trajectory helps."""
    qi, qm, Z = batch["question_ids"], batch["question_mask"], batch["Z"]
    sm = batch.get("sender_mask")
    if sm is None:
        sm = torch.ones(Z.shape[:2], dtype=torch.bool, device=Z.device)
    questions, targets = list(batch["questions"]), list(batch["targets"])
    B = Z.shape[0]
    pairs = [wrong_index(B, batch.get("ids"), s, Z.device) for s in negative_shifts(B, n_neg, sample_neg)]
    n = len(pairs)

    # one compressor pass on [right; wrong_1; ...; wrong_n]: same question, another row's trajectory
    sids = batch.get("sender_ids")  # relay prompt+latent: a wrong arm also gets the other row's prompt
    kw = {} if sids is None else dict(sender_ids=list(sids) + [sids[i] for idx, _ in pairs for i in idx.tolist()])
    M_all = compressor(torch.cat([qi] * (n + 1)), torch.cat([qm] * (n + 1)),
                       torch.cat([Z] + [Z[idx] for idx, _ in pairs]),
                       torch.cat([sm] + [sm[idx] for idx, _ in pairs]), **kw)
    M = M_all[:B]
    logp, mask, ids = receiver.token_logprobs(M_all, questions * (n + 1), targets * (n + 1))
    J = j_from_logprobs(logp, mask, ids)
    J_right, J_wrong = J[:B], J[B:].view(n, B)

    task = J_right.mean()
    if n:
        vf = torch.stack([v for _, v in pairs]).float().to(J.device)                   # [n, B]
        per_row = (F.softplus((J_right[None] - J_wrong + delta) / tau) * vf).sum(0) / vf.sum(0).clamp_min(1)
        has = (vf.sum(0) > 0).float()
        contrast = (per_row * has).sum() / has.sum().clamp_min(1)
        n_pairs = vf.sum()
    else:
        vf, contrast, n_pairs = None, task.new_zeros(()), task.new_zeros(())

    with torch.no_grad():
        raw = raw_prefix(Z, sm, sids, None if sids is None else compressor.embed_ids)
        logp_z, mask_z, _ = receiver.token_logprobs(raw, questions, targets)
    js = js_divergence(logp_z, logp[:B], mask[:B] & mask_z).mean()
    if sids is None:
        smf = sm.float()
        z_mean = (Z.float() * smf[:, :, None, None]).sum((1, 2)) / (smf.sum(1, keepdim=True) * Z.shape[2])
    else:  # mean over the whole relay of the row (prompt embeddings and latent steps)
        z_mean = torch.stack([r.mean(0) for r in raw])
    anchor = (M.mean(1) - z_mean).pow(2).sum(-1).mean()
    align = js + alpha * anchor.to(js.device)

    w_con = weight(contrast.detach(), lam_con, lam_con_ref or F.softplus(torch.tensor(delta / tau)).item())
    w_align = weight(align.detach(), lam_align, lam_align_ref)
    total = task + w_con * contrast + w_align * align
    with torch.no_grad():
        gap = ((J_wrong - J_right[None]) * vf).sum() / n_pairs.clamp_min(1) if n else task.new_zeros(())
    return dict(total=total, task=task, contrast=contrast, align=align, js=js, anchor=anchor, lam_con=w_con,
                lam_align=w_align, gap=gap, J_right=J_right.detach(), J_wrong=J_wrong.detach(), n_pairs=n_pairs)
