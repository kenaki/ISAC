#!/usr/bin/env python
"""Embed-and-classify switch gate on ALFWorld 4B, after Shnitzer et al. (arXiv 2309.15789): embed what the
sender was given, predict each channel's success with a binary classifier, send the channel predicted to do
better. The rules were fixed before the 790 blind games were played (docs/switch-gate-notes.md, 2026-12-07).

  games    unseen 134, seen 140 (answers.csv), blind 790 (answers_blind.csv, written by gate_check.py)
  label    the greedy play of each channel, 0/1
  input    main    the sender's state at the last prompt position, last layer (h1_layers[:, -1])
           second  plan 0's mean state (note_mean); a sentence encoder on the task text (--st, optional)
  model    main    standardise -> PCA 32 -> two logistic heads (C = 1): P(latent wins), P(text wins)
           second  5 nearest neighbours by cosine on the standardised input; a head = the neighbours' mean label
  rule     the default channel is the one that wins more training games. The other channel is sent when its
           predicted success is higher by a margin m, m from {0, .05, .1, .15, .2, .3}, chosen by an inner
           5-fold run on the training games only (largest gain; ties go to the larger m)
  folds    5 folds by task folder (type, object, receptacle, room), 20 fold assignments averaged
  view 1   every game, cross-fitted
  view 2   train on every game outside unseen, test on unseen (greedy play and the 4 sampled plays)
  compared always latent, always text, type lookup (same folds), check gate, classifier, classifier then
           check, per-game oracle, the classifier on inputs shuffled across messages
  pass bar view 1, main input and model: the gain over the better single channel is above the type lookup's
           and its bootstrap range over task folders excludes 0

Run in the container from interlat/, no GPU (after gate_check.py, which writes the check's flags):
  python /work/ISAC/scripts/alfworld/gate_embed.py

The same gate on BIRD val (--bench bird): 439 questions x 4 notes, both channels scored on every note; folds
by database; text is the channel checked first there, and a SQL that names a table or column the database
does not have is the flag. No type lookup (val questions carry no difficulty). View 1 only.
  python /work/ISAC/scripts/alfworld/gate_embed.py --bench bird
"""
import argparse
import csv
import json
import os

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
GATE = os.path.join(RESULTS, "alfworld-4b-gate")
MARGINS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)


# ---------------------------------------------------------------- data
def load_bird(a):
    def rows(run, arm):
        out = {}
        for l in open(os.path.join("results_bird", run, "rows.jsonl")):
            r = json.loads(l)
            if r["arm"] == arm:
                err = str(r.get("error") or "")
                out[(r["qid"], int(r["j"]))] = (int(bool(r["correct"])), int("no such table" in err or "no such column" in err), r["db_id"])
        return out
    lat, txt = rows(a.bird_latent, "latent"), rows(a.bird_text, "text")
    keys = sorted(lat)
    assert keys == sorted(txt), "the two BIRD runs do not score the same notes"
    z = np.load(a.bird_vectors)
    qpos = {q: i for i, q in enumerate(z["qids"])}
    npos = {n: i for i, n in enumerate(z["note_ids"])}
    note = {(r["qid"], int(r["j"])): r["note_id"] for r in csv.DictReader(open(a.bird_features))}
    d = {"L": np.array([lat[k][0] for k in keys]), "T": np.array([txt[k][0] for k in keys]),
         "flag": np.array([lat[k][1] for k in keys]), "flagT": np.array([txt[k][1] for k in keys]),
         "folder": np.array([lat[k][2] for k in keys]), "type": np.array(["all"] * len(keys)),
         "set": np.array(["val"] * len(keys)), "group": np.array(["val"] * len(keys)),
         "msg": np.array([q for q, _ in keys]), "games": []}
    X = {"prompt state": z["h1_layers"][[qpos[q] for q, _ in keys], -1].astype(np.float32),
         "plan state": z["note_mean"][[npos[note[k]] for k in keys]].astype(np.float32)}
    return d, X


def load(a):
    flags = {(r["game"], r["play"]): int(r["flag"]) for r in csv.DictReader(open(a.flags))}
    games = []
    for r in csv.DictReader(open(a.answers)):
        s = [f"s{k + 1}" for k in range(len(r["latent_plays"]))]
        games.append({"game": r["game"], "set": r["set"], "group": r["set"], "folder": r["game"].split("/")[1],
                      "type": r["type"], "message": r["message"], "src": "full",
                      "L": int(r["latent_greedy"]), "T": int(r["text_greedy"]), "flag": flags[(r["game"], "greedy")],
                      "Ls": [int(c) for c in r["latent_plays"]], "Ts": [int(c) for c in r["text_plays"]],
                      "Fs": [flags[(r["game"], k)] for k in s]})
    if os.path.exists(a.answers_blind):
        for r in csv.DictReader(open(a.answers_blind)):
            games.append({"game": r["game"], "set": "blind", "group": r["group"], "folder": r["task_folder"],
                          "type": r["type"], "message": r["message"], "src": "blind", "L": int(r["latent_greedy"]),
                          "T": int(r["text_greedy"]), "flag": int(r["flag"]), "Ls": [], "Ts": [], "Fs": []})
    vec = {}
    for src, csv_path, npz_path in (("full", a.features, a.vectors), ("blind", a.features_blind, a.vectors_blind)):
        if not any(g["src"] == src for g in games):
            continue
        note = {r["qid"]: r["note_id"] for r in csv.DictReader(open(csv_path)) if r["j"] == "0"}
        z = np.load(npz_path)
        qpos = {q: i for i, q in enumerate(z["qids"])}
        npos = {n: i for i, n in enumerate(z["note_ids"])}
        for m in {g["message"] for g in games if g["src"] == src}:
            vec[(src, m)] = (z["h1_layers"][qpos[m], -1].astype(np.float32), z["note_mean"][npos[note[m]]].astype(np.float32))
    d = {k: np.array([g[k] for g in games]) for k in ("set", "group", "folder", "type", "L", "T", "flag")}
    d["flagT"] = np.zeros(len(games), int)   # the text actor's first thought was flagged in 0 of 810 plays
    d["msg"] = np.array([g["src"] + ":" + g["message"] for g in games])
    d["games"] = games
    X = {"prompt state": np.stack([vec[(g["src"], g["message"])][0] for g in games]),
         "plan state": np.stack([vec[(g["src"], g["message"])][1] for g in games])}
    if a.st and os.path.exists(a.st):
        z = np.load(a.st)
        pos = {k: i for i, k in enumerate(z["keys"])}
        X["sentence encoder"] = z["emb"][[pos[m] for m in d["msg"]]].astype(np.float32)
    return d, X


# ---------------------------------------------------------------- model
def prepare(X, tr, k):
    """Standardise on the training rows; with k, also PCA on them. Returns every row transformed."""
    Z = StandardScaler().fit(X[tr]).transform(X)
    if not k:
        return Z
    pca = PCA(n_components=min(k, len(tr) - 1, Z.shape[1]), random_state=0).fit(Z[tr])
    P = pca.transform(Z)
    return P / (P[tr].std(0) + 1e-8)


def head(model, Z, y, tr, te):
    """Predicted success on the rows te from the rows tr."""
    if model == "logistic":
        if len(set(y[tr])) < 2:
            return np.full(len(te), float(y[tr].mean()))
        return LogisticRegression(C=1.0, max_iter=5000).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
    A = Z[te] / (np.linalg.norm(Z[te], axis=1, keepdims=True) + 1e-8)
    B = Z[tr] / (np.linalg.norm(Z[tr], axis=1, keepdims=True) + 1e-8)
    near = np.argpartition(-(A @ B.T), 4, axis=1)[:, :5]
    return y[tr][near].mean(1)


def folds_of(folders, rng, n=5):
    ids = np.unique(folders)
    order = dict(zip(rng.permutation(ids), range(len(ids))))
    return np.array([order[f] % n for f in folders])


def send_latent(pL, pT, default_latent, m):
    return ~(pT - pL > m) if default_latent else (pL - pT > m)


def fit_route(model, Z, d, tr, te, rng):
    """Latent or text (True = latent) for the rows te, everything chosen on the rows tr."""
    L, T = d["L"], d["T"]
    default_latent = L[tr].mean() >= T[tr].mean()
    inner = folds_of(d["folder"][tr], rng)
    pL, pT = np.zeros(len(tr)), np.zeros(len(tr))
    for k in range(5):
        i, o = tr[inner != k], tr[inner == k]
        pL[inner == k], pT[inner == k] = head(model, Z, L, i, o), head(model, Z, T, i, o)
    best = max(L[tr].mean(), T[tr].mean())
    gains = [np.where(send_latent(pL, pT, default_latent, m), L[tr], T[tr]).mean() - best for m in MARGINS]
    m = max(mm for mm, g in zip(MARGINS, gains) if g >= max(gains) - 1e-12)
    return send_latent(head(model, Z, L, tr, te), head(model, Z, T, tr, te), default_latent, m), m


def type_lookup(d, tr, te):
    L, T = d["L"], d["T"]
    default_latent = L[tr].mean() >= T[tr].mean()
    out = np.full(len(te), default_latent)
    for t in set(d["type"][te]):
        rows = tr[d["type"][tr] == t]
        if len(rows) and L[rows].mean() != T[rows].mean():
            out[d["type"][te] == t] = L[rows].mean() > T[rows].mean()
    return out


def crossfit(model, X, k, d, reps, seed=0, shuffle=False):
    """Per game, the share of fold assignments in which the gate sent latent; and the margins chosen."""
    n = len(d["L"])
    rng = np.random.default_rng(seed)
    if shuffle:  # the same vectors, handed to other messages
        ids = np.unique(d["msg"])
        first = {m: np.flatnonzero(d["msg"] == m)[0] for m in ids}
        swap = dict(zip(ids, rng.permutation(ids)))
        X = X[[first[swap[m]] for m in d["msg"]]]
    lat, lookup, ms = np.zeros(n), np.zeros(n), []
    for _ in range(reps):
        fold = folds_of(d["folder"], rng)
        for f in range(5):
            tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            r, m = fit_route(model, prepare(X, tr, k), d, tr, te, rng)
            lat[te] += r
            lookup[te] += type_lookup(d, tr, te)
            ms.append(m)
    return lat / reps, lookup / reps, ms


# ---------------------------------------------------------------- scores
def won(lat, d, check=False):
    """Expected wins per game when latent is sent with probability lat. With check, the channel sent is
    checked and a flagged output goes to the other channel."""
    L, T = d["L"], d["T"]
    if check:
        L, T = np.where(d["flag"] == 1, d["T"], d["L"]), np.where(d["flagT"] == 1, d["L"], d["T"])
    return lat * L + (1 - lat) * T


def line(name, g, d, rows, reps=4000, seed=0):
    """Gain of the per-game outcomes g over the better single channel on the rows, with a range over task folders."""
    L, T, F = d["L"][rows], d["T"][rows], d["folder"][rows]
    g = g[rows]
    gain = g.mean() - max(L.mean(), T.mean())
    rng = np.random.default_rng(seed)
    ids = np.unique(F)
    at = {f: np.flatnonzero(F == f) for f in ids}
    bs = []
    for _ in range(reps):
        i = np.concatenate([at[f] for f in rng.choice(ids, len(ids))])
        bs.append(g[i].mean() - max(L[i].mean(), T[i].mean()))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"  {name:44s} {g.sum():7.1f} of {len(g)} = {100 * g.mean():5.1f}%   {100 * gain:+5.1f}  [{100 * lo:+5.1f}, {100 * hi:+5.1f}]", flush=True)
    return {"wins": round(float(g.sum()), 2), "rate": round(100 * float(g.mean()), 2), "gain": round(100 * float(gain), 2),
            "range95": [round(100 * float(lo), 2), round(100 * float(hi), 2)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="alfworld", choices=["alfworld", "bird"])
    ap.add_argument("--bird_latent", default="bird-4b-latent-s1-2000-val")
    ap.add_argument("--bird_text", default="bird-4b-text-s1-1000-val")
    ap.add_argument("--bird_features", default=os.path.join(RESULTS, "bird-4b-gate", "features_val.csv"))
    ap.add_argument("--bird_vectors", default="data/bird/gate/features_val.npz")
    ap.add_argument("--answers", default=os.path.join(GATE, "answers.csv"))
    ap.add_argument("--answers_blind", default=os.path.join(GATE, "answers_blind.csv"))
    ap.add_argument("--flags", default=os.path.join(GATE, "check_flags.csv"))
    ap.add_argument("--features", default=os.path.join(GATE, "features.csv"))
    ap.add_argument("--vectors", default="data/alfworld/gate/features.npz")
    ap.add_argument("--features_blind", default=os.path.join(GATE, "features_blind.csv"))
    ap.add_argument("--vectors_blind", default="data/alfworld/gate/features_blind.npz")
    ap.add_argument("--st", default="data/alfworld/gate/sentence_emb.npz", help="optional: keys (set:message) and emb")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--shuffles", type=int, default=20)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    bird = a.bench == "bird"
    a.out = a.out or os.path.join(RESULTS, "bird-4b-gate" if bird else "alfworld-4b-gate", "gate_embed.json")
    d, X = load_bird(a) if bird else load(a)
    n = len(d["L"])
    sets = {s: int((d["set"] == s).sum()) for s in ("unseen", "seen", "blind", "val")}
    first_latent = np.zeros(n) if bird else np.ones(n)   # the channel the check gate sends first
    print(f"{a.bench}: {n} games ({sets}), {len(np.unique(d['msg']))} messages, {len(np.unique(d['folder']))} folds units "
          f"(task folders / databases); latent {d['L'].sum()} wins, text {d['T'].sum()}, either {np.maximum(d['L'], d['T']).sum()}", flush=True)
    if not bird and not sets["blind"]:
        print("NOTE: no blind games yet. This is a dry run on the games already looked at, not the planned result.", flush=True)
    out = {"games": n, "sets": sets, "view1": {}, "view2": {}, "margins": {}}
    arms = [("prompt state", "logistic", 32), ("prompt state", "knn", 0), ("plan state", "logistic", 32)]
    if "sentence encoder" in X:
        arms.append(("sentence encoder", "logistic", 32))
    every = np.arange(n)

    # ---- view 1: every game, cross-fitted ----
    print(f"\nView 1: every game cross-fitted, 5 folds by task folder x {a.reps} assignments. Gain over the better channel, range over task folders.")
    v = out["view1"]
    routes = {}
    for inp, model, k in arms:
        routes[(inp, model)] = crossfit(model, X[inp], k, d, a.reps)
    lookup = routes[arms[0][:2]][1]
    v["always latent"] = line("always latent", d["L"].astype(float), d, every)
    v["always text"] = line("always text", d["T"].astype(float), d, every)
    v["type lookup"] = line("type lookup, same folds", won(lookup, d), d, every)
    v["check gate"] = line("check gate (no fitting)", won(first_latent, d, check=True), d, every)
    for inp, model, k in arms:
        lat, _, ms = routes[(inp, model)]
        tag = f"{inp}, {model}"
        v[tag] = line(f"classifier: {tag}", won(lat, d), d, every)
        v[tag + ", then check"] = line(f"classifier: {tag}, then check", won(lat, d, check=True), d, every)
        v[tag]["sent_text_pct"] = round(100 * float(1 - lat.mean()), 1)
        out["margins"][tag] = {str(m): ms.count(m) for m in MARGINS}
    v["oracle"] = line("per-game oracle", np.maximum(d["L"], d["T"]).astype(float), d, every)
    inp, model, k = arms[0]
    sh = []
    for s in range(a.shuffles):
        lat, _, _ = crossfit(model, X[inp], k, d, max(1, a.reps // 4), seed=1000 + s, shuffle=True)
        sh.append(100 * (won(lat, d).mean() - max(d["L"].mean(), d["T"].mean())))
    main_gain = v[f"{inp}, {model}"]["gain"]
    v["shuffled"] = {"gain_mean": round(float(np.mean(sh)), 2), "gain_sd": round(float(np.std(sh)), 2),
                     "p": round(float((np.sum(np.array(sh) >= main_gain) + 1) / (len(sh) + 1)), 3)}
    print(f"  {'main classifier on shuffled inputs':44s} gain {np.mean(sh):+.1f} +- {np.std(sh):.1f} over {len(sh)} shuffles; "
          f"p(shuffled >= real) = {v['shuffled']['p']}")
    main = v[f"{inp}, {model}"]
    passed = main["gain"] > v["type lookup"]["gain"] and main["range95"][0] > 0
    out["pass_bar"] = {"main_gain": main["gain"], "type_lookup_gain": v["type lookup"]["gain"], "range95": main["range95"], "passed": bool(passed)}
    print(f"  pass bar (main: {inp}, {model}): gain {main['gain']:+.1f} against the type lookup's {v['type lookup']['gain']:+.1f}, "
          f"range [{main['range95'][0]:+.1f}, {main['range95'][1]:+.1f}] -> {'PASSES' if passed else 'does not pass'}")
    print("  by set (always latent / always text / main classifier / check gate / main then check), games won:")
    lat = routes[arms[0][:2]][0]
    for s in ("unseen", "seen", "blind", "validation", "left_out_train", "valid_train"):
        rows = np.flatnonzero((d["set"] == s) | (d["group"] == s))
        if len(rows):
            vals = [d["L"][rows].sum(), d["T"][rows].sum(), won(lat, d)[rows].sum(), won(first_latent, d, True)[rows].sum(),
                    won(lat, d, True)[rows].sum()]
            v[f"set {s}"] = [round(float(x), 1) for x in vals] + [len(rows)]
            print(f"    {s:15s} {len(rows):4d} games: " + " / ".join(f"{x:.1f}" for x in vals))

    # ---- view 2: train outside unseen, test on unseen ----
    tr, te = np.flatnonzero(d["set"] != "unseen"), np.flatnonzero(d["set"] == "unseen")
    if sets["blind"] and not bird:
        print(f"\nView 2: train on the {len(tr)} games outside unseen, test on the {len(te)} unseen games.")
        v2 = out["view2"]
        G = [d["games"][i] for i in te]
        Ls, Ts = np.array([g["Ls"] for g in G], float), np.array([g["Ts"] for g in G], float)
        Fs = np.array([g["Fs"] for g in G], float)
        samp = {"L": Ls.mean(1), "T": Ts.mean(1), "LC": np.where(Fs == 1, Ts.mean(1, keepdims=True), Ls).mean(1)}
        d2 = {"L": samp["L"], "T": samp["T"], "folder": d["folder"][te]}
        u = np.arange(len(te))
        v2["greedy always latent"] = line("greedy: always latent", d["L"].astype(float), d, te)
        v2["greedy check gate"] = line("greedy: check gate", won(np.ones(n), d, True), d, te)
        v2["sampled always latent"] = line("4 sampled plays: always latent", samp["L"], d2, u)
        v2["sampled always text"] = line("4 sampled plays: always text", samp["T"], d2, u)
        v2["sampled check gate"] = line("4 sampled plays: check gate", samp["LC"], d2, u)
        for inp, model, k in arms:
            rng = np.random.default_rng(0)
            Z = prepare(X[inp], tr, k)
            lat = np.mean([fit_route(model, Z, d, tr, te, rng)[0] for _ in range(a.reps)], 0)
            full = np.zeros(n)
            full[te] = lat
            tag = f"{inp}, {model}"
            v2["greedy " + tag] = line(f"greedy: {tag}", won(full, d), d, te)
            v2["sampled " + tag] = line(f"4 sampled plays: {tag}", lat * samp["L"] + (1 - lat) * samp["T"], d2, u)
            v2["sampled " + tag + ", then check"] = line(f"4 sampled plays: {tag}, then check",
                                                         lat * samp["LC"] + (1 - lat) * samp["T"], d2, u)
            v2["sampled " + tag]["sent_text_pct"] = round(100 * float(1 - lat.mean()), 1)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
