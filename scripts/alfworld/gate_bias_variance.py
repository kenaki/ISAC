#!/usr/bin/env python
"""Bias and variance of the ALFWorld 4B switch gates and of the two actors, from the answers on disk.

No new rollouts. Three parts, all on the 134 unseen games (78 sender messages, 4 sampled plays per channel):

  actors     per channel, the variance of one play split into between games (some games are harder) and
             within a game (the same game replayed with another seed), and the share of games that are
             always lost / always won / mixed.

  gate, as a predictor of D = latent win rate - text win rate (two heads, D^ = p^_latent - p^_text):
             held-out squared error = noise + bias^2 + variance
               noise     play noise in the measured D (4 plays per channel), from p(1-p)/3 per channel
               bias^2    (average prediction over retrainings - true D)^2
               variance  spread of the prediction over retrainings
             The "constant" row predicts the same D for every game; its bias^2 is the true spread of D
             across games, i.e. everything there is to learn.

  gate, as a decision (one head = the main gate, two heads, and the task-type lookup):
             flips       how often a retrained gate disagrees with its own majority choice
             average     success of one retrained gate, averaged over retrainings
             majority    success of the majority-vote gate (the gate with its variance removed)
             variance cost = majority - average;  bias = ceiling - majority

Retraining = a bootstrap over sender messages (draw 78 with replacement); a game is only ever predicted by
gates whose draw left its message out, so the scores are not flattered by the game's own plays.

  python scripts/alfworld/gate_bias_variance.py            (numpy + scikit-learn, no GPU, about 1 min)
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_train import MAIN_SET, baselines, design, fit_prob, load  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def predict(blocks, d, tr, te):
    """One head: P(latent is the better channel). Two heads: predicted win rate of each channel."""
    L, T = d["L"], d["T"]
    Xtr, Xte = design(blocks, tr, te)
    D = L[tr] - T[tr]
    q = fit_prob(Xtr, (D > 0).astype(int), np.abs(D), Xte)
    heads = []
    for p in (L[tr], T[tr]):
        X2 = np.vstack([Xtr, Xtr]); y2 = np.r_[np.ones(len(tr)), np.zeros(len(tr))].astype(int)
        heads.append(fit_prob(X2, y2, np.r_[p, 1 - p], Xte))
    return q, heads[0], heads[1]


def type_lookup(d, tr, te):
    """Send latent unless text won more on the training games of the same task type."""
    L, T, typ = d["L"], d["T"], d["type"]
    out = np.ones(len(te), bool)
    for j, i in enumerate(te):
        s = tr[typ[tr] == typ[i]]
        out[j] = (len(s) == 0) or (L[s].mean() >= T[s].mean())
    return out


def actors(d, U):
    out = {}
    for name, key, plays in (("latent", "L", "plays_L"), ("text", "T", "plays_T")):
        p = d[key][U]
        P = np.array([d[plays][i] for i in U])                      # [games, 4]
        n = P.shape[1]
        within = float((p * (1 - p) * n / (n - 1)).mean())          # unbiased p(1-p), averaged over games
        total = float(p.mean() * (1 - p.mean()))
        seed_rates = P.mean(0)
        out[name] = {
            "success": float(p.mean()), "total_var": total, "within_game_var": within,
            "between_game_var": total - within, "between_share": (total - within) / total,
            "always_lost": float((p == 0).mean()), "always_won": float((p == 1).mean()),
            "mixed": float(((p > 0) & (p < 1)).mean()),
            "sd_of_one_replay_pred": float(np.sqrt((p * (1 - p) * n / (n - 1)).sum()) / len(p)),
            "sd_of_one_replay_seen": float(seed_rates.std(ddof=1)), "per_seed": [float(x) for x in seed_rates],
        }
    L, T = d["L"][U], d["T"][U]
    D = L - T
    noise = float((L * (1 - L) / 3 + T * (1 - T) / 3).mean())
    out["D"] = {"mean": float(D.mean()), "observed_var": float(D.var()), "noise_var": noise,
                "true_var": float(D.var() - noise), "reliability": float((D.var() - noise) / D.var())}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", default=f"{ROOT}/results/alfworld-4b-gate/answers.csv")
    ap.add_argument("--features", default=f"{ROOT}/results/alfworld-4b-gate/features.csv")
    ap.add_argument("--vectors", default=f"{ROOT}/interlat/data/alfworld/gate/features.npz")
    ap.add_argument("--out", default=f"{ROOT}/results/alfworld-4b-gate/gate_bias_variance.json")
    ap.add_argument("--n_boot", type=int, default=500, help="retrainings")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    d, feats, _ = load(a)
    U = np.flatnonzero(d["unseen"])
    L, T, g = d["L"][U], d["T"][U], d["group"][U]
    D = L - T
    n = len(U)
    b = baselines(d)
    base = max(b["always_latent"], b["always_text"])
    ceiling = base + b["lookup_ceiling_gain"]
    res = {"actors": actors(d, U), "settings": {k: os.path.relpath(v, ROOT) if isinstance(v, str) and v.startswith(ROOT) else v for k, v in vars(a).items()}, "baselines": b, "regression": {}, "decision": {}}

    print(f"=== actors, {n} unseen games, 4 plays per channel at T 0.3")
    print(f"    {'channel':8s} {'success':>8s} {'var of one play':>16s} {'between games':>14s} {'within game':>12s} "
          f"{'always lost':>12s} {'mixed':>6s} {'always won':>11s} {'sd of one replay (predicted / seen over 4 seeds)':>50s}")
    for k in ("latent", "text"):
        r = res["actors"][k]
        print(f"    {k:8s} {100 * r['success']:7.1f}% {r['total_var']:16.3f} {r['between_game_var']:8.3f} ({100 * r['between_share']:.0f}%) "
              f"{r['within_game_var']:12.3f} {100 * r['always_lost']:11.0f}% {100 * r['mixed']:5.0f}% {100 * r['always_won']:10.0f}% "
              f"{100 * r['sd_of_one_replay_pred']:28.1f} / {100 * r['sd_of_one_replay_seen']:.1f} pts")
    r = res["actors"]["D"]
    print(f"    D = latent - text: mean {r['mean']:+.3f}, measured variance {r['observed_var']:.4f} = play noise {r['noise_var']:.4f} "
          f"+ true spread {r['true_var']:.4f} ({100 * r['reliability']:.0f}% of the measured variance is real)\n")

    # bootstrap over messages; predictions only for the messages left out of the draw
    rng = np.random.default_rng(a.seed)
    msgs = np.unique(g); rows_of = {m: np.flatnonzero(g == m) for m in msgs}
    draws = []
    for _ in range(a.n_boot):
        pick = rng.choice(msgs, len(msgs))
        tr = np.concatenate([rows_of[m] for m in pick])
        te = np.flatnonzero(~np.isin(g, pick))
        draws.append((tr, te))

    boot_idx = [np.concatenate([rows_of[m] for m in rng.choice(msgs, len(msgs))]) for _ in range(2000)]

    def ci(x):                                       # 95% range of a per-game mean, bootstrap over messages
        v = [x[i].mean() for i in boot_idx]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    def summarise_decision(pick):                    # pick: [boot, games], nan where the game was in the draw
        seen = ~np.isnan(pick)
        rate = np.nanmean(pick, 0)
        major = rate >= 0.5
        flips = np.where(major, 1 - rate, rate)
        routed = np.nansum(np.where(pick == 1, L, T) * seen, 0) / seen.sum(0)
        avg, maj = float(routed.mean()), float(np.where(major, L, T).mean())
        return {"flips": float(flips.mean()), "sends_latent": float(rate.mean()), "average": avg, "majority": maj,
                "variance_cost": maj - avg, "variance_cost_ci": ci(np.where(major, L, T) - routed),
                "majority_gain": maj - base, "majority_gain_ci": ci(np.where(major, L, T) - (L if L.mean() >= T.mean() else T)),
                "bias_vs_ceiling": ceiling - maj, "bias_vs_hindsight": b["hindsight"] - maj}

    def summarise_regression(pred, target, noise):   # pred: [boot, games]
        m, v = np.nanmean(pred, 0), np.nanvar(pred, 0)
        mse = np.nanmean((pred - target) ** 2, 0)
        b2 = (m - target) ** 2 - noise
        return {"mse": float(mse.mean()), "noise": float(noise.mean()), "variance": float(v.mean()), "variance_ci": ci(v),
                "bias2": float(b2.mean()), "bias2_ci": ci(b2), "_bias2": b2}

    nD, nL, nT = L * (1 - L) / 3 + T * (1 - T) / 3, L * (1 - L) / 3, T * (1 - T) / 3
    sets = {"constant (no clues)": None, "type lookup": "lookup", **feats}
    for name, blocks in sets.items():
        q, pL, pT = (np.full((a.n_boot, n), np.nan) for _ in range(3))
        for k, (tr, te) in enumerate(draws):
            if blocks is None:
                q[k, te], pL[k, te], pT[k, te] = float(L[tr].mean() >= T[tr].mean()), L[tr].mean(), T[tr].mean()
            elif blocks == "lookup":
                q[k, te] = type_lookup(d, U[tr], U[te])
            else:
                q[k, te], pL[k, te], pT[k, te] = predict(blocks, d, U[tr], U[te])
        one = np.where(np.isnan(q), np.nan, (q >= 0.5).astype(float))
        res["decision"][name] = {"one head": summarise_decision(one)}
        if blocks != "lookup":
            two = np.where(np.isnan(pL), np.nan, (pL >= pT).astype(float))
            res["decision"][name]["two heads"] = summarise_decision(two)
            res["regression"][name] = {"D": summarise_regression(pL - pT, D, nD), "latent": summarise_regression(pL, L, nL),
                                       "text": summarise_regression(pT, T, nT)}
            for k2 in ("D", "latent", "text"):
                r = res["regression"][name][k2]
                r["bias2_minus_constant_ci"] = ci(r["_bias2"] - res["regression"]["constant (no clues)"][k2]["_bias2"])
        print(f"done: {name}", file=sys.stderr, flush=True)
    for r in res["regression"].values():
        for k2 in r:
            r[k2].pop("_bias2")

    print(f"=== gate as a predictor of D (two heads), held-out squared error = noise + bias^2 + variance   ({a.n_boot} retrainings)")
    print(f"    {'clues':42s} {'error':>7s} {'noise':>7s} {'bias^2':>7s} {'vs constant, 95% range':>24s} {'variance':>9s}   {'latent head: bias^2 / var':>26s} {'text head: bias^2 / var':>25s}")
    for name, r in res["regression"].items():
        x, l, t = r["D"], r["latent"], r["text"]
        print(f"  {'*' if name == MAIN_SET else ' '} {name:42s} {x['mse']:7.4f} {x['noise']:7.4f} {x['bias2']:7.4f}       [{x['bias2_minus_constant_ci'][0]:+.4f}, {x['bias2_minus_constant_ci'][1]:+.4f}] {x['variance']:9.4f}   "
              f"{l['bias2']:15.4f} / {l['variance']:.4f} {t['bias2']:16.4f} / {t['variance']:.4f}")

    print(f"\n=== gate as a decision; always latent {100 * base:.1f}%, lookup ceiling {100 * ceiling:.1f}%, hindsight {100 * b['hindsight']:.1f}%")
    for head in ("one head", "two heads"):
        print(f"  {head}")
        print(f"    {'clues':42s} {'flips':>6s} {'to latent':>9s} {'average':>8s} {'majority':>9s} {'variance cost':>14s} {'95% range':>14s} {'majority gain':>14s} {'95% range':>14s} {'bias (to ceiling)':>18s}")
        for name, r in res["decision"].items():
            if head not in r:
                continue
            x = r[head]
            print(f"  {'*' if (name == MAIN_SET and head == 'one head') else ' '} {name:42s} {100 * x['flips']:5.0f}% {100 * x['sends_latent']:8.0f}% "
                  f"{100 * x['average']:7.1f}% {100 * x['majority']:8.1f}% {100 * x['variance_cost']:+13.1f}   [{100 * x['variance_cost_ci'][0]:+.1f}, {100 * x['variance_cost_ci'][1]:+.1f}] "
                  f"{100 * x['majority_gain']:+13.1f}   [{100 * x['majority_gain_ci'][0]:+.1f}, {100 * x['majority_gain_ci'][1]:+.1f}] {100 * x['bias_vs_ceiling']:+17.1f}")
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
