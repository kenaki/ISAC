#!/usr/bin/env python
"""Evaluation harness and non-language-model gates for the ALFWorld 4B label table. numpy only, no GPU.

Table: results/alfworld-4b-gate-sampled/label_table.csv (scripts/alfworld/traces_to_labels.py).
A gate picks latent or text for each game from features known before the plays. Its score is the average
win rate of the picked channel on the game (latent_p or text_p, each out of 4 plays).

How a gate is judged
  - 5-fold cross-fitting over sender messages, so a game is scored by a gate that never saw its message
    or any game that shares it; repeated with different fold assignments.
  - gain = the gate's win rate minus always-latent (the better fixed channel here), in points, with a 95%
    range from resampling messages (games of one message stay together).
  - shuffled: the same pipeline with the features given to the wrong messages. Its gain should be about 0.
    p = share of shuffles that did as well as the real features.
  - ceiling: pick the channel per message on two of the four seeds, score it on the other two. What a gate
    that knew the message could keep once luck is taken out.
Gates: a model predicts D = latent_p - text_p from the features; latent is sent when D >= 0.
  ridge          ridge regression (alpha 1 on the few hand-made features, 100 on the 384-number embeddings)
  nearest games  the mean D of the 10 training games whose embedding is most similar
Embedding gates need bge_small.npz and bge_small_chunked.npz next to the table (scripts/alfworld/embed_text.py,
with and without --chunked).

Run:  python scripts/alfworld/gate_baselines.py
"""
import csv
import itertools
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parents[2] / "results/alfworld-4b-gate-sampled"
TABLE, EMBEDDINGS, CHUNKED = DIR / "label_table.csv", DIR / "bge_small.npz", DIR / "bge_small_chunked.npz"
FOLDS, REPEATS, SHUFFLES, BOOT = 5, 20, 200, 2000
rng = np.random.default_rng(0)


def load():
    rows = list(csv.DictReader(open(TABLE)))
    col = lambda k: np.array([r[k] for r in rows])
    plays = lambda k: np.array([[int(c) for c in r[k]] for r in rows])
    return dict(pl=col("latent_p").astype(float), pt=col("text_p").astype(float),
                lat=plays("latent_plays"), txt=plays("text_plays"),
                msg=np.unique(col("message"), return_inverse=True)[1], type=col("type"), room=col("room"),
                plan=np.log(col("plan_tokens").astype(float)))


def onehot(v):
    return (v[:, None] == np.unique(v)[None, :]).astype(float)


def ridge(Xtr, ytr, Xte, alpha):
    """Ridge regression with an unpenalised intercept; columns are standardised on the training games."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (ytr - ytr.mean()))
    return B @ w + ytr.mean()


def nearest(Xtr, ytr, Xte, g, k=10):
    """Mean of y over the k training games most similar to each test game (rows of X are unit length)."""
    return ytr[np.argsort(-(Xte @ Xtr.T), axis=1)[:, :k]].mean(1)


def crossfit(X, d, msg, predict, repeats, tie_latent=True):
    """Out-of-fold picks, shape [repeats, games]; True = latent. predict(Xtrain, dtrain, Xtest, messages of Xtrain) -> D."""
    picks = np.zeros((repeats, len(d)), bool)               # a tie (output 0) goes to latent if tie_latent else to text
    for r in range(repeats):
        fold = rng.permutation(msg.max() + 1)[msg] % FOLDS
        for k in range(FOLDS):
            te = fold == k
            out = predict(X[~te], d[~te], X[te], msg[~te])
            picks[r, te] = out >= 0 if tie_latent else out > 0
    return picks


def shuffled(X, msg):
    """Give every message another message's features (kept the same inside a message)."""
    first = np.array([np.flatnonzero(msg == m)[0] for m in range(msg.max() + 1)])
    return X[first[rng.permutation(len(first))][msg]]


def interval(g, msg):
    """95% range of the mean of per-game values g, resampling messages."""
    s, n = np.bincount(msg, g), np.bincount(msg)
    idx = rng.integers(0, len(s), (BOOT, len(s)))
    return np.percentile(s[idx].sum(1) / n[idx].sum(1), [2.5, 97.5])


HEADER = f"{'gate':44s} {'gain':>6s} {'95% range':>16s} {'shuffled':>13s} {'p':>5s} {'to latent':>10s}"


def evaluate(name, X, predict, D, shuffle=shuffled):
    """Cross-fit one gate, print its row: gain over the better fixed channel, its range, the shuffled-feature null.
    D needs pl, pt (the two channels' win rates per item) and msg (the group to split on)."""
    pl, pt, msg = D["pl"], D["pt"], D["msg"]
    d, latent_better = pl - pt, pl.mean() >= pt.mean()
    base = pl if latent_better else pt
    picks = crossfit(X, d, msg, predict, REPEATS, latent_better)
    g = np.where(picks, pl, pt).mean(0) - base                    # per-item gain over always sending the better channel
    lo, hi = interval(g, msg)
    null = np.array([(np.where(p, pl, pt) - base).mean() for p in
                     (crossfit(shuffle(X, msg), d, msg, predict, 3, latent_better) for _ in range(SHUFFLES))])
    print(f"{name:44s} {100 * g.mean():+6.1f} [{100 * lo:+5.1f}, {100 * hi:+5.1f}] "
          f"{100 * null.mean():+6.1f} ±{100 * null.std():4.1f} {(null >= g.mean()).mean():5.2f} {100 * picks.mean():9.0f}%", flush=True)


def ceiling(D):
    """Choose the channel per message on two seeds, score it on the other two (all ordered splits)."""
    out = []
    for a in itertools.combinations(range(4), 2):
        b = [s for s in range(4) if s not in a]
        gain = []
        for m in range(D["msg"].max() + 1):
            g = D["msg"] == m
            pick_latent = D["lat"][g][:, a].sum() >= D["txt"][g][:, a].sum()
            won = (D["lat"] if pick_latent else D["txt"])[g][:, b].mean()
            gain.append((won - D["lat"][g][:, b].mean()) * g.sum())
        out.append(sum(gain) / len(D["msg"]))
    return 100 * np.mean(out)


def main():
    D = load()
    pl, pt, msg, n = D["pl"], D["pt"], D["msg"], len(D["pl"])
    print(f"{n} games, {msg.max() + 1} messages | always latent {100 * pl.mean():.1f}%, always text {100 * pt.mean():.1f}%, "
          f"coin flip {50 * (pl + pt).mean():.1f}%  (gain {50 * (pt - pl).mean():+.1f})")
    print(f"ceiling (choose per message on 2 seeds, score on the other 2): {ceiling(D):+.1f} points over always-latent\n")

    ridge_with = lambda alpha: lambda Xtr, ytr, Xte, g: ridge(Xtr, ytr, Xte, alpha)
    gates = {"ridge: task type": (np.hstack([onehot(D["type"])]), ridge_with(1.0)),
             "ridge: room": (onehot(D["room"]), ridge_with(1.0)),
             "ridge: task type + room": (np.hstack([onehot(D["type"]), onehot(D["room"])]), ridge_with(1.0)),
             "ridge: plan length": (D["plan"][:, None], ridge_with(1.0)),
             "ridge: type + room + plan length": (np.hstack([onehot(D["type"]), onehot(D["room"]), D["plan"][:, None]]), ridge_with(1.0))}
    if EMBEDDINGS.exists() and CHUNKED.exists():
        E, C = np.load(EMBEDDINGS), np.load(CHUNKED)
        unit = lambda *a: np.hstack(a) / np.sqrt(len(a))                  # concatenation, unit length again
        for what, X in (("goal", E["goal"]), ("plan, first 510 tokens", E["plan"]),
                        ("plan, all chunks", C["plan"]), ("goal + plan, all chunks", unit(E["goal"], C["plan"]))):
            gates[f"ridge: bge-small {what}"] = (X, ridge_with(100.0))
            gates[f"nearest games: bge-small {what}"] = (X, nearest)
    print(HEADER)
    for name, (X, predict) in gates.items():
        evaluate(name, X, predict, D)


if __name__ == "__main__":
    main()
