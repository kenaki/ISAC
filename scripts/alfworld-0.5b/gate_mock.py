"""Mock switch gate on the ALFWorld 0.5B bench: logistic regression, cross-fitted.

Question: from what the sender knows before the actor plays, can we tell which of two arms (A or B)
will do better on this game?

  label    1 if arm A won more of its 4 sampled plays than arm B, 0 if fewer; ties are left out of
           training; each game is weighted by the size of the gap
  model    standardise -> (optional PCA) -> logistic regression
  cross-fitting  5 folds; every game is predicted by a model that never saw it, nor any game that
           shares its sender message
  score    play the arm the gate picked and average that arm's win rate on the game

Checks printed next to the result
  shuffle  the same pipeline with the features scrambled across messages; its gain should be about 0
  control  the same pipeline on the two text actors (cot42 vs cot43)
  positive control  the same pipeline predicting "is this game won at all?", which does have signal

Run anywhere with numpy + scikit-learn (the container has both):
    python /work/ISAC/scripts/alfworld-0.5b/gate_mock.py
"""
import argparse
import csv
import json

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ARMS = ("latent", "latent_wrong", "cot42", "cot43")
SCALARS = ("plan_len", "n_recep", "ent_first", "ent_mean", "ent_max", "ent_first32", "nll_mean")


# ---------------------------------------------------------------- data
def load(table, states):
    rows = list(csv.DictReader(open(table)))
    z = np.load(states)
    order = {g: i for i, g in enumerate(z["games"])}
    idx = np.array([order[r["game"]] for r in rows])
    p = {a: np.array([float(r[f"{a}_p"]) for r in rows]) for a in ARMS}                 # win rate over 4 plays
    plays = {a: np.array([[int(c) for c in r[f"{a}_plays"]] for r in rows]) for a in ARMS}  # [games, 4]
    types = sorted({r["task_type"] for r in rows})
    onehot = np.array([[float(r["task_type"] == t) for t in types] for r in rows])
    scal = np.array([[float(r[k]) for k in SCALARS] for r in rows])
    scal[:, 0] = np.log(scal[:, 0])                                                      # plan length is long-tailed
    mids = sorted({r["message_id"] for r in rows})
    group = np.array([mids.index(r["message_id"]) for r in rows])                        # games sharing a message
    # A feature set is a list of blocks; a block is (matrix, PCA size or None).
    feats = {
        "Gate B: first-token entropy": [(scal[:, [2]], None)],
        "task type": [(onehot, None)],
        "scalars (type, plan length, entropies)": [(onehot, None), (scal, None)],
        "Gate C: prompt state (PCA 16)": [(z["h_prompt"][idx], 16)],
        "plan state (PCA 16)": [(z["h_plan"][idx], 16)],
        "everything": [(onehot, None), (scal, None), (z["h_prompt"][idx], 16), (z["h_plan"][idx], 16)],
    }
    return rows, p, plays, group, feats


# ---------------------------------------------------------------- model
def design(blocks, tr, te):
    """Standardise (and PCA) each block on the training games only, then stack the blocks."""
    Xtr, Xte = [], []
    for M, k in blocks:
        sc = StandardScaler().fit(M[tr])
        a, b = sc.transform(M[tr]), sc.transform(M[te])
        if k:
            pca = PCA(n_components=min(k, a.shape[0] - 1, a.shape[1])).fit(a)
            a, b = pca.transform(a), pca.transform(b)
            s = a.std(0) + 1e-8
            a, b = a / s, b / s
        Xtr.append(a); Xte.append(b)
    return np.hstack(Xtr), np.hstack(Xte)


def fold_ids(group, n_folds, rng):
    """Folds over sender messages, so games that share a message stay together."""
    g = rng.permutation(group.max() + 1)
    return (np.argsort(g)[group]) % n_folds


def crossfit(blocks, y, w, use, group, rng, n_folds=5, C=1.0):
    """Out-of-fold P(y = 1) for every game. `use` marks the games allowed in training."""
    fold = fold_ids(group, n_folds, rng)
    prob = np.zeros(len(y))
    for k in range(n_folds):
        te = fold == k
        tr = (~te) & use
        if len(set(y[tr])) < 2:                         # only one class to learn from
            prob[te] = float(y[tr].mean() > 0.5)
            continue
        Xtr, Xte = design(blocks, tr, te)
        clf = LogisticRegression(C=C, max_iter=2000).fit(Xtr, y[tr], sample_weight=w[tr])
        prob[te] = clf.predict_proba(Xte)[:, 1]
    return prob


def gate_picks(blocks, pa, pb, group, rng):
    d = pa - pb
    return crossfit(blocks, (d > 0).astype(int), np.abs(d), d != 0, group, rng) > 0.5   # True = send arm A


def shuffled(blocks, group, rng):
    """Give every message another message's features (kept constant within a message)."""
    first = np.array([np.flatnonzero(group == g)[0] for g in range(group.max() + 1)])
    src = first[rng.permutation(len(first))][group]
    return [(M[src], k) for M, k in blocks]


# ---------------------------------------------------------------- scoring
def routed(pick_a, pa, pb):
    return np.where(pick_a, pa, pb).mean()


def lookup_ceiling(A, B):
    """A gate that already knows the game: pick on 2 plays, score on the other 2 (all 3 splits, both ways)."""
    out = []
    for h1, h2 in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
        for u, v in ((h1, h2), (h2, h1)):
            a1, b1, a2, b2 = A[:, u].mean(1), B[:, u].mean(1), A[:, v].mean(1), B[:, v].mean(1)
            default = a2 if a1.mean() >= b1.mean() else b2
            out.append(np.where(a1 > b1, a2, np.where(a1 < b1, b2, default)).mean())
    return float(np.mean(out))


def evaluate_pair(a, b, p, plays, group, feats, repeats, n_shuffle, n_boot, seed):
    pa, pb = p[a], p[b]
    n = len(pa)
    base = max(pa.mean(), pb.mean())
    res = {"always_" + a: pa.mean(), "always_" + b: pb.mean(), "lookup_ceiling": lookup_ceiling(plays[a], plays[b]),
           "hindsight": np.maximum(pa, pb).mean(), "gates": {}}
    for name, blocks in feats.items():
        rng = np.random.default_rng(seed)
        picks = np.array([gate_picks(blocks, pa, pb, group, rng) for _ in range(repeats)])    # [repeats, games]
        acc = float(np.mean([routed(pk, pa, pb) for pk in picks]))
        rate = float(picks.mean())
        # uncertainty from which games we happened to have (the gate is not refitted)
        boot = []
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            boot.append(np.mean([routed(pk[i], pa[i], pb[i]) for pk in picks]) - max(pa[i].mean(), pb[i].mean()))
        # the same pipeline on scrambled features
        null = np.array([routed(gate_picks(shuffled(blocks, group, rng), pa, pb, group, rng), pa, pb) - base
                         for _ in range(n_shuffle)])
        res["gates"][name] = {"accuracy": acc, "gain": acc - base, "rate_" + a: rate,
                              "random_same_rate": rate * pa.mean() + (1 - rate) * pb.mean(),
                              "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                              "shuffle_mean": float(null.mean()), "shuffle_sd": float(null.std()),
                              "p_value": float((null >= acc - base).mean())}
    return res


def difficulty_control(p, group, feats, repeats, seed):
    """Positive control: can the same pipeline tell which games get won at all?"""
    win = np.mean([p[a] for a in ARMS], 0)
    y = (win >= 0.5).astype(int)
    out = {}
    for name, blocks in feats.items():
        rng = np.random.default_rng(seed)
        auc = [roc_auc_score(y, crossfit(blocks, y, np.ones(len(y)), np.ones(len(y), bool), group, rng))
               for _ in range(repeats)]
        rng = np.random.default_rng(seed + 1)
        null = [roc_auc_score(y, crossfit(shuffled(blocks, group, rng), y, np.ones(len(y)), np.ones(len(y), bool), group, rng))
                for _ in range(repeats)]
        out[name] = {"auroc": float(np.mean(auc)), "auroc_shuffled": float(np.mean(null))}
    return out, float(y.mean())


# ---------------------------------------------------------------- report
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default="/work/ISAC/results/alfworld-0.5b-gate/label_table.csv")
    ap.add_argument("--states", default="/work/ISAC/interlat/logs/alfworld-0.5b/gate_labels_t03/sender_states.npz")
    ap.add_argument("--out", default="/work/ISAC/results/alfworld-0.5b-gate/mock_gate.json")
    ap.add_argument("--repeats", type=int, default=20, help="different fold assignments, averaged")
    ap.add_argument("--n_shuffle", type=int, default=200)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows, p, plays, group, feats = load(args.table, args.states)
    print(f"{len(rows)} games, {group.max() + 1} sender messages, 4 plays per arm\n")
    results = {}
    for a, b, what in (("latent", "cot42", "the switch"), ("latent", "cot43", "the switch, other text actor"),
                       ("cot42", "cot43", "CONTROL: two text actors")):
        r = evaluate_pair(a, b, p, plays, group, feats, args.repeats, args.n_shuffle, args.n_boot, args.seed)
        results[f"{a}_vs_{b}"] = r
        print(f"=== {a} vs {b}  ({what})")
        print(f"    always {a} {100 * r['always_' + a]:.1f}%   always {b} {100 * r['always_' + b]:.1f}%   "
              f"lookup ceiling {100 * r['lookup_ceiling']:.1f}%   hindsight {100 * r['hindsight']:.1f}%")
        print(f"    {'features':40s} {'success':>8s} {'gain':>7s} {'95% range':>16s} {'shuffled':>13s} {'p':>5s} {'sends ' + a:>14s}")
        for name, g in r["gates"].items():
            print(f"    {name:40s} {100 * g['accuracy']:7.1f}% {100 * g['gain']:+6.1f} "
                  f"[{100 * g['ci'][0]:+5.1f}, {100 * g['ci'][1]:+5.1f}] "
                  f"{100 * g['shuffle_mean']:+5.1f} ± {100 * g['shuffle_sd']:.1f} {g['p_value']:5.2f} {100 * g['rate_' + a]:13.0f}%")
        print()
    diff, share = difficulty_control(p, group, feats, args.repeats, args.seed)
    results["difficulty_control"] = diff
    print(f"=== POSITIVE CONTROL: is the game won at least half the time? ({100 * share:.0f}% of games are)")
    print(f"    {'features':40s} {'AUROC':>7s} {'shuffled':>9s}   (0.5 = guessing)")
    for name, d in diff.items():
        print(f"    {name:40s} {d['auroc']:7.3f} {d['auroc_shuffled']:9.3f}")
    json.dump(results, open(args.out, "w"), indent=2)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
