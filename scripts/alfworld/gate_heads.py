#!/usr/bin/env python
"""Does the choice of predictor on top of the embeddings matter? Four heads on the bge-small vectors.

Same harness, table and scoring as gate_baselines.py (cross-fitting over messages, shuffled-feature null).
Heads, each fitted on the training games of a fold only:
  ridge, tuned     linear layer on the 384 numbers; the penalty is chosen from 1..10000 by an inner 5-fold
                   cross-validation over messages (squared error on D = latent_p - text_p)
  PCA 10 + ridge   the same, on the 10 main directions of the training vectors
  PCA 10 + logistic  yes/no "does latent win more", each game weighted by its lead; ties left out; L2 penalty 1
  PCA 10 + MLP     one hidden layer of 8 tanh units on the same 10 numbers, squared error on D, weight decay,
                   200 full-batch Adam steps (no tuning)
Inputs: the goal, the plan (all chunks), and both together. Latent is sent when the head's output is >= 0.

Run:  python scripts/alfworld/gate_heads.py [embeddings.npz]   (default: the bge-small files; needs numpy, torch;
      about 10 minutes). With a file name, its goal and plan arrays are used whole (no chunking), e.g. qwen3_0p6b.npz.
"""
import sys

import numpy as np
import torch

import gate_baselines as gb
from gate_baselines import rng

ALPHAS, PCS = (1.0, 10.0, 100.0, 1000.0, 10000.0), 10
gb.SHUFFLES = 100


def project(Xtr, Xte, k):
    """Keep the k main directions of the training vectors."""
    mu = Xtr.mean(0)
    V = np.linalg.svd(Xtr - mu, full_matrices=False)[2][:k].T
    return (Xtr - mu) @ V, (Xte - mu) @ V


def standardise(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    return (Xtr - mu) / sd, (Xte - mu) / sd


def ridge_dual(A, y, B, alpha):
    """Ridge with an unpenalised intercept, solved in the games' space (fewer games than columns)."""
    return B @ (A.T @ np.linalg.solve(A @ A.T + alpha * np.eye(len(A)), y - y.mean())) + y.mean()


def ridge_tuned(Xtr, ytr, Xte, g, k=None):
    if k:
        Xtr, Xte = project(Xtr, Xte, k)
    A, B = standardise(Xtr, Xte)
    fold = rng.permutation(g.max() + 1)[np.unique(g, return_inverse=True)[1]] % 5     # inner folds over messages
    err = np.zeros(len(ALPHAS))
    for f in range(5):
        tr, va = fold != f, fold == f
        a, b = standardise(A[tr], A[va])
        err += [((ridge_dual(a, ytr[tr], b, al) - ytr[va]) ** 2).sum() for al in ALPHAS]
    return ridge_dual(A, ytr, B, ALPHAS[err.argmin()])


def logistic(Xtr, ytr, Xte, g, lam=1.0, balance=False):
    A, B = standardise(*project(Xtr, Xte, PCS))
    keep = ytr != 0
    A, y, w = A[keep], (ytr[keep] > 0).astype(float), np.abs(ytr[keep])
    if y.min() == y.max():
        return np.full(len(B), y[0] - 0.5)
    w = w / w.mean()
    if balance:                                                       # latent-wins and text-wins weigh the same in total
        w[y == 1] *= w[y == 0].sum() / w[y == 1].sum()
    A1, B1 = np.c_[A, np.ones(len(A))], np.c_[B, np.ones(len(B))]
    reg = lam * np.eye(A1.shape[1])
    reg[-1, -1] = 0                                                   # the intercept is not penalised
    beta = np.zeros(A1.shape[1])
    for _ in range(25):                                               # Newton steps
        p = 1 / (1 + np.exp(-A1 @ beta))
        H = A1.T @ (A1 * (w * p * (1 - p))[:, None]) + reg
        beta += np.linalg.solve(H, A1.T @ (w * (y - p)) - reg @ beta)
    return B1 @ beta


def mlp(Xtr, ytr, Xte, g, hidden=8, steps=200):
    A, B = (torch.tensor(a, dtype=torch.float32) for a in standardise(*project(Xtr, Xte, PCS)))
    y = torch.tensor(ytr, dtype=torch.float32)[:, None]
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(PCS, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=0.05)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.mse_loss(net(A), y).backward()
        opt.step()
    with torch.no_grad():
        return net(B)[:, 0].numpy()


def main():
    D = gb.load()
    E, C = (np.load(gb.DIR / sys.argv[1]),) * 2 if len(sys.argv) > 1 else (np.load(gb.EMBEDDINGS), np.load(gb.CHUNKED))
    inputs = {"goal": E["goal"], "plan": C["plan"], "goal + plan": np.hstack([E["goal"], C["plan"]]) / np.sqrt(2)}
    heads = {"ridge, tuned": ridge_tuned, "PCA 10 + ridge, tuned": lambda *a: ridge_tuned(*a, k=PCS),
             "PCA 10 + logistic": logistic, "PCA 10 + MLP": mlp}
    print(f"always latent {100 * D['pl'].mean():.1f}%, always text {100 * D['pt'].mean():.1f}%; gains are over always-latent\n")
    print(gb.HEADER)
    for what, X in inputs.items():
        for head, predict in heads.items():
            gb.evaluate(f"{head}: {what}", X, predict, D)


if __name__ == "__main__":
    main()
