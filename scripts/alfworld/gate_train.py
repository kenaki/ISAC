#!/usr/bin/env python
"""Learned switch gates on ALFWorld 4B: from the sender's clues, which channel (latent or text) to send?

Inputs: the answers (gate_labels.py), the clue table and its vectors (gate_features.py). Clues join on
message = qid, plan 0. The rules below were fixed before the first run (docs/switch-gate-notes.md).

  main set   the 134 unseen games (78 sender messages), 4 sampled plays per channel
  label      one head: 1 if latent won more of its plays than text, 0 if fewer; ties are left out of
             training; weight = size of the gap D = latent win rate - text win rate
             two heads: one model per channel predicts that channel's win rate; send latent if its
             prediction is higher
  model      standardise -> (optional PCA) -> logistic regression, C = 1
  cross-fitting  5 folds over sender messages, so a game is never predicted by a model that saw a game
             with the same message; averaged over several fold assignments
  score      play the channel the gate picked: mean of that channel's win rate, minus the better channel
  +seen      the seen games (one greedy play per channel) added to training only, at a low weight

Printed next to each gate: a bootstrap interval over messages, the same pipeline on clues shuffled across
messages (gain should be about 0), and a blind check (train on all unseen games, score on the seen games).
Baselines: always latent / text, the task-type lookup chosen on the other messages, the lookup ceiling
(choose on 2 plays, score on the other 2) and hindsight. Positive control: "is the game won at all?".

Run from anywhere with numpy + scikit-learn (the container has both), no GPU:
  docker exec -i interlat python /work/ISAC/scripts/alfworld/gate_train.py
"""
import argparse
import csv
import json

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SENDER = ("log_note_tokens", "h1_entropy", "ent_mean", "ent_max", "ent_first8", "ent_frac_gt1")
CONTENT = ("quotes_goal", "log_obj_mentions", "other_appliances", "plan_steps", "room_types_share",
           "recep_not_in_room", "plans_recep_jaccard", "plans_cos", "plans_len_cv")
MAIN = ("log_note_tokens", "ent_mean", "h1_entropy", "other_appliances")
MAIN_SET = "main: type + 4 scalars"


# ---------------------------------------------------------------- data
def load(a):
    ans = list(csv.DictReader(open(a.answers)))
    feat = {r["qid"]: r for r in csv.DictReader(open(a.features)) if r["j"] == "0"}
    z = np.load(a.vectors)
    qpos = {q: i for i, q in enumerate(z["qids"])}
    npos = {n: i for i, n in enumerate(z["note_ids"])}
    f = [feat[r["message"]] for r in ans]
    d = {
        "unseen": np.array([r["set"] == "unseen" for r in ans]),
        "L": np.array([float(r["latent_p"]) for r in ans]), "T": np.array([float(r["text_p"]) for r in ans]),
        "plays_L": [[int(c) for c in r["latent_plays"]] for r in ans],
        "plays_T": [[int(c) for c in r["text_plays"]] for r in ans],
        "type": np.array([x["type"] for x in f]),
    }
    mids = sorted({r["message"] for r in ans})
    d["group"] = np.array([mids.index(r["message"]) for r in ans])          # games sharing a message
    col = lambda k: np.array([float(x[k]) for x in f])
    scal = {k: col(k) for k in ("h1_entropy", "ent_mean", "ent_max", "ent_first8", "ent_frac_gt1", "quotes_goal",
                                "other_appliances", "plan_steps", "room_types_share", "recep_not_in_room",
                                "plans_recep_jaccard", "plans_cos", "plans_len_cv")}
    scal["log_note_tokens"] = np.log(col("note_tokens"))
    scal["log_obj_mentions"] = np.log1p(col("obj_mentions"))
    types = sorted(set(d["type"]))
    onehot = np.array([[float(t == u) for u in types] for t in d["type"]])
    stack = lambda keys: np.column_stack([scal[k] for k in keys])
    plan = z["note_mean"][[npos[x["note_id"]] for x in f]].astype(np.float32)
    prompt = z["h1_layers"][[qpos[x["qid"]] for x in f], -1].astype(np.float32)
    # a clue set is a list of blocks; a block is (matrix over all games, PCA size or None)
    feats = {
        "1 task type": [(onehot, None)],
        "2a sender scalars": [(stack(SENDER), None)],
        "2b plan content": [(stack(CONTENT), None)],
        MAIN_SET: [(onehot, None), (stack(MAIN), None)],
        "2 full: type + scalars + content": [(onehot, None), (stack(SENDER), None), (stack(CONTENT), None)],
        "3 plan state PCA 8 (exploratory)": [(plan, 8)],
        "3 prompt state PCA 8 (exploratory)": [(prompt, 8)],
        "3 type + plan state PCA 8 (exploratory)": [(onehot, None), (plan, 8)],
    }
    names = {MAIN_SET: [f"type={t}" for t in types] + list(MAIN)}
    return d, feats, names


# ---------------------------------------------------------------- model
def design(blocks, tr, te):
    """Standardise (and PCA) each block on the training rows only, then stack the blocks."""
    Xtr, Xte = [], []
    for M, k in blocks:
        sc = StandardScaler().fit(M[tr])
        x, y = sc.transform(M[tr]), sc.transform(M[te])
        if k:
            pca = PCA(n_components=min(k, x.shape[0] - 1, x.shape[1]), random_state=0).fit(x)
            x, y = pca.transform(x), pca.transform(y)
            s = x.std(0) + 1e-8
            x, y = x / s, y / s
        Xtr.append(x); Xte.append(y)
    return np.hstack(Xtr), np.hstack(Xte)


def fit_prob(Xtr, y, w, Xte, C=1.0):
    keep = w > 0
    if len(set(y[keep])) < 2:                       # one class only
        return np.full(len(Xte), float(y[keep].mean() > 0.5) if keep.any() else 0.5)
    return LogisticRegression(C=C, max_iter=5000).fit(Xtr[keep], y[keep], sample_weight=w[keep]).predict_proba(Xte)[:, 1]


def pick_latent(blocks, d, tr, te, head, seen_w):
    """Gate choice (True = latent) for the rows te, from a model trained on the unseen rows tr (+ seen)."""
    L, T = d["L"], d["T"]
    seen = np.flatnonzero(~d["unseen"]) if seen_w > 0 else np.array([], int)
    rows = np.concatenate([tr, seen])
    scale = np.concatenate([np.ones(len(tr)), np.full(len(seen), seen_w)])
    Xtr, Xte = design(blocks, rows, te)
    if head == "one":
        D = L[rows] - T[rows]
        return fit_prob(Xtr, (D > 0).astype(int), np.abs(D) * scale, Xte) >= 0.5
    probs = []
    for p in (L[rows], T[rows]):                    # a win rate of 0.75 = a win at weight 0.75 + a loss at 0.25
        X2 = np.vstack([Xtr, Xtr]); y2 = np.r_[np.ones(len(rows)), np.zeros(len(rows))].astype(int)
        probs.append(fit_prob(X2, y2, np.r_[p * scale, (1 - p) * scale], Xte))
    return probs[0] >= probs[1]


def fold_ids(groups_unseen, n_folds, rng):
    ids = np.unique(groups_unseen)
    order = dict(zip(rng.permutation(ids), range(len(ids))))
    return np.array([order[g] % n_folds for g in groups_unseen])


def crossfit(blocks, d, rng, head, seen_w, n_folds=5):
    U = np.flatnonzero(d["unseen"])
    fold = fold_ids(d["group"][U], n_folds, rng)
    pick = np.zeros(len(U), bool)
    for k in range(n_folds):
        pick[fold == k] = pick_latent(blocks, d, U[fold != k], U[fold == k], head, seen_w)
    return pick                                      # over the unseen games, in order


def shuffled(blocks, group, rng):
    """Give every message another message's clues (kept constant within a message)."""
    first = np.array([np.flatnonzero(group == g)[0] for g in range(group.max() + 1)])
    src = first[rng.permutation(len(first))][group]
    return [(M[src], k) for M, k in blocks]


# ---------------------------------------------------------------- scoring
def evaluate(blocks, d, head, seen_w, a):
    U = np.flatnonzero(d["unseen"])
    L, T, g = d["L"][U], d["T"][U], d["group"][U]
    base = max(L.mean(), T.mean())
    rng = np.random.default_rng(a.seed)
    picks = np.array([crossfit(blocks, d, rng, head, seen_w) for _ in range(a.repeats)])      # [repeats, games]
    routed = np.where(picks, L, T).mean(0)                                                     # per game
    msgs = np.unique(g); by = {m: np.flatnonzero(g == m) for m in msgs}
    boot = []
    for _ in range(a.n_boot):
        i = np.concatenate([by[m] for m in rng.choice(msgs, len(msgs))])
        boot.append(routed[i].mean() - max(L[i].mean(), T[i].mean()))
    null = np.array([np.where(crossfit(shuffled(blocks, d["group"], rng), d, rng, head, seen_w), L, T).mean() - base
                     for _ in range(a.n_shuffle)])
    gain = routed.mean() - base
    return {"success": float(routed.mean()), "gain": float(gain), "sends_latent": float(picks.mean()),
            "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "shuffle_mean": float(null.mean()), "shuffle_sd": float(null.std()), "p_value": float((null >= gain).mean())}


def blind_seen(blocks, d, head):
    """Train on every unseen game, choose for the seen games, score on their single greedy plays."""
    U, S = np.flatnonzero(d["unseen"]), np.flatnonzero(~d["unseen"])
    pick = pick_latent(blocks, d, U, S, head, 0.0)
    L, T = d["L"][S], d["T"][S]
    win = L != T
    return {"routed_wins": int(np.where(pick, L, T).sum()), "latent_wins": int(L.sum()), "text_wins": int(T.sum()),
            "games": int(len(S)), "winner_games": int(win.sum()), "agree": int((pick[win] == (L[win] > T[win])).sum()),
            "sends_latent": float(pick.mean())}


def baselines(d):
    U = np.flatnonzero(d["unseen"])
    L, T, g, typ = d["L"][U], d["T"][U], d["group"][U], d["type"][U]
    A = np.array([d["plays_L"][i] for i in U]); B = np.array([d["plays_T"][i] for i in U])
    lookup = []
    for h1, h2 in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
        for u, v in ((h1, h2), (h2, h1)):
            a1, b1, a2, b2 = A[:, u].mean(1), B[:, u].mean(1), A[:, v].mean(1), B[:, v].mean(1)
            default = a2 if a1.mean() >= b1.mean() else b2
            lookup.append(np.where(a1 > b1, a2, np.where(a1 < b1, b2, default)).mean() - max(a2.mean(), b2.mean()))
    out = np.zeros(len(U))
    for m in np.unique(g):                           # task-type lookup, chosen on the other messages
        te = g == m
        for i in np.flatnonzero(te):
            s = (~te) & (typ == typ[i])
            out[i] = L[i] if (not s.any() or L[s].mean() >= T[s].mean()) else T[i]
    return {"always_latent": float(L.mean()), "always_text": float(T.mean()), "type_lookup": float(out.mean()),
            "lookup_ceiling_gain": float(np.mean(lookup)), "hindsight": float(np.maximum(L, T).mean()),
            "games": int(len(U)), "messages": int(len(np.unique(g))),
            "games_with_a_winner": int((L != T).sum())}


def difficulty_control(feats, d, a):
    """Positive control: can the same pipeline tell which unseen games get won at all?"""
    U = np.flatnonzero(d["unseen"])
    y = ((d["L"][U] + d["T"][U]) / 2 >= 0.5).astype(int)
    out = {}
    for name, blocks in feats.items():
        res = []
        for bl, seed in ((blocks, a.seed), (None, a.seed + 1)):
            rng = np.random.default_rng(seed)
            auc = []
            for _ in range(a.repeats):
                b = bl if bl is not None else shuffled(blocks, d["group"], rng)
                fold = fold_ids(d["group"][U], 5, rng)
                prob = np.zeros(len(U))
                for k in range(5):
                    tr, te = U[fold != k], U[fold == k]
                    Xtr, Xte = design(b, tr, te)
                    prob[fold == k] = fit_prob(Xtr, y[fold != k], np.ones(len(tr)), Xte)
                auc.append(roc_auc_score(y, prob))
            res.append(float(np.mean(auc)))
        out[name] = {"auroc": res[0], "auroc_shuffled": res[1]}
    return out, float(y.mean())


# ---------------------------------------------------------------- report
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", default="/work/ISAC/results/alfworld-4b-gate/answers.csv")
    ap.add_argument("--features", default="/work/ISAC/results/alfworld-4b-gate/features.csv")
    ap.add_argument("--vectors", default="/work/ISAC/interlat/data/alfworld/gate/features.npz")
    ap.add_argument("--out", default="/work/ISAC/results/alfworld-4b-gate/gate_train.json")
    ap.add_argument("--repeats", type=int, default=20, help="different fold assignments, averaged")
    ap.add_argument("--n_shuffle", type=int, default=200)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seen_weight", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    d, feats, names = load(a)
    b = baselines(d)
    base = max(b["always_latent"], b["always_text"])
    print(f"unseen: {b['games']} games, {b['messages']} messages, {b['games_with_a_winner']} games where one channel won more plays")
    print(f"always latent {100 * b['always_latent']:.1f}%   always text {100 * b['always_text']:.1f}%   "
          f"type lookup {100 * b['type_lookup']:.1f}% ({100 * (b['type_lookup'] - base):+.1f})   "
          f"lookup ceiling {100 * b['lookup_ceiling_gain']:+.1f}   hindsight {100 * b['hindsight']:.1f}%\n")
    results = {"baselines": b, "gates": {}, "settings": vars(a)}
    variants = (("one head", "one", 0.0), ("one head + seen", "one", a.seen_weight),
                ("two heads", "two", 0.0), ("two heads + seen", "two", a.seen_weight))
    for vname, head, sw in variants:
        print(f"=== {vname}" + ("   (the main gate is the row marked *)" if vname == "one head" else ""))
        print(f"    {'clues':42s} {'success':>8s} {'gain':>6s} {'95% range':>15s} {'shuffled':>12s} {'p':>5s} {'to latent':>9s}"
              + ("   blind check on seen" if sw == 0 else ""))
        for name, blocks in feats.items():
            r = evaluate(blocks, d, head, sw, a)
            line = (f"  {'*' if (name == MAIN_SET and vname == 'one head') else ' '} {name:42s} {100 * r['success']:7.1f}% "
                    f"{100 * r['gain']:+6.1f} [{100 * r['ci'][0]:+5.1f}, {100 * r['ci'][1]:+5.1f}] "
                    f"{100 * r['shuffle_mean']:+5.1f} ± {100 * r['shuffle_sd']:.1f} {r['p_value']:5.2f} {100 * r['sends_latent']:8.0f}%")
            if sw == 0:
                s = blind_seen(blocks, d, head)
                r["blind_seen"] = s
                line += (f"   {s['routed_wins']}/{s['games']} (latent {s['latent_wins']}, text {s['text_wins']}); "
                         f"right on {s['agree']}/{s['winner_games']} winner games")
            results["gates"][f"{vname} | {name}"] = r
            print(line, flush=True)
        print()

    # the main gate fitted on every unseen game: which way each clue pushes
    U = np.flatnonzero(d["unseen"])
    D = d["L"][U] - d["T"][U]
    X, _ = design(feats[MAIN_SET], U, U)
    clf = LogisticRegression(C=1.0, max_iter=5000).fit(X[D != 0], (D[D != 0] > 0).astype(int), sample_weight=np.abs(D[D != 0]))
    results["main_coefficients"] = dict(zip(names[MAIN_SET], map(float, clf.coef_[0])))
    print("main gate fitted on all unseen games, standardised weights (+ pushes to latent):")
    print("    " + ", ".join(f"{k} {v:+.2f}" for k, v in results["main_coefficients"].items()) + "\n")

    diff, share = difficulty_control(feats, d, a)
    results["difficulty_control"] = diff
    print(f"=== positive control: is the game won at least half the time? ({100 * share:.0f}% of unseen games are)")
    print(f"    {'clues':42s} {'AUROC':>7s} {'shuffled':>9s}   (0.5 = guessing)")
    for name, v in diff.items():
        print(f"    {name:42s} {v['auroc']:7.3f} {v['auroc_shuffled']:9.3f}")
    json.dump(results, open(a.out, "w"), indent=1)
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
