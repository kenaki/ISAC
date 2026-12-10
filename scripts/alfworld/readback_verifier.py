#!/usr/bin/env python
"""Readback verifier: does the receiver's first thought match the goal the sender was given?

A sentence encoder embeds the goal sentence (u) and the actor's first thought (v); a logistic head on
[u*v, |u-v|] gives P(mismatch). The gate that uses it: send the latent message, let the receiver write its
first thought, and send the plan's words instead when P(mismatch) is above the cut.

No game outcome is used to build it:
  pairs    the games of interlat/datasets/alfworld_dataset.json that are not among the 1,064 evaluation games
           (2,964). (goal, the expert's first thought) is a match. The same thought with another game's goal
           is a mismatch, three kinds: another object (same task type, same receptacle when there is one),
           another task type (same object; not to or from the two-object type), a random game.
  encoder  Qwen/Qwen3-Embedding-0.6B, frozen, pinned to REVISION; last-token pooling, the same instruction in
           front of goal and thought, half precision, 256 tokens.
  head     standardise, logistic regression (balanced classes). A fifth of the task folders is held out; C is
           the one of (0.001, 0.01, 0.1) with the highest AUROC on the held-out pairs.
  cut      the score above which 5% of the held-out true pairs lie.

Run in the container from interlat/ (GPU, 2 minutes):
  python /work/ISAC/scripts/alfworld/readback_verifier.py fit     writes results/alfworld-4b-gate/readback_verifier.npz
                                                                  and never overwrites it
  python /work/ISAC/scripts/alfworld/readback_verifier.py plan0   what the saved verifier flags on the plays of
                                                                  plan 0 (the games it was designed on: a
                                                                  description, not a test)
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ISAC = os.path.abspath(os.path.join(HERE, "..", ".."))
GATE = os.path.join(ISAC, "results", "alfworld-4b-gate")
MODEL_FILE = os.path.join(GATE, "readback_verifier.npz")
TRAIN_FILE = os.path.join(ISAC, "interlat", "datasets", "alfworld_dataset.json")
ENCODER = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
INSTRUCT = "Instruct: Identify the household task that this text is about\nQuery:"
SEED, CUT, CS, MAX_TOKENS, BATCH = 0, 0.05, (0.001, 0.01, 0.1), 256, 64

_enc = None


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def thought_of(conversations):
    """The actor's first reply up to its action."""
    gpt = [t["value"] for t in conversations if t["from"] == "gpt"]
    return gpt[0].split("Action:")[0].strip() if gpt else ""


def trial_of(game):
    return re.search(r"trial_T\d+_\d+_\d+", game).group(0)


def embed(texts):
    """Unit-length embeddings, in the order given."""
    global _enc
    import torch
    from transformers import AutoModel, AutoTokenizer
    if _enc is None:
        tok = AutoTokenizer.from_pretrained(ENCODER, revision=REVISION)
        model = AutoModel.from_pretrained(ENCODER, revision=REVISION, dtype=torch.float16).eval().to("cuda")
        _enc = (tok, model)
    tok, model = _enc
    texts = [INSTRUCT + t for t in texts]
    out = []
    with torch.no_grad():
        for s in range(0, len(texts), BATCH):
            b = tok(texts[s:s + BATCH], padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt").to("cuda")
            h = model(**b).last_hidden_state
            if bool(b["attention_mask"][:, -1].sum() == b["attention_mask"].shape[0]):   # padded on the left
                e = h[:, -1]
            else:
                e = h[torch.arange(h.shape[0]), b["attention_mask"].sum(1) - 1]
            out.append(torch.nn.functional.normalize(e.float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def features(u, v):
    return np.hstack([u * v, np.abs(u - v)])


def load():
    z = np.load(MODEL_FILE)
    return {k: z[k] for k in z.files}


def mismatch(model, goals, thoughts):
    """P(mismatch) of each (goal, thought) pair under the saved head."""
    x = (features(embed(list(goals)), embed(list(thoughts))) - model["mean"]) / model["scale"]
    return 1 / (1 + np.exp(-(x @ model["coef"] + model["intercept"])))


def evaluation_games():
    """The 1,064 games with their plan-0 greedy outcomes: seen and unseen (answers.csv), blind (answers_blind.csv)."""
    games = []
    for r in csv.DictReader(open(os.path.join(GATE, "answers.csv"))):
        task, trial = r["game"].split("/")[1:3]
        games.append({"key": (task, trial), "set": r["set"], "group": r["set"], "source": "/".join(r["game"].split("/")[:3]),
                      "task_folder": task, "type": r["type"], "message": "full:" + r["message"], "goal": r["goal"],
                      "latent0": int(r["latent_greedy"]), "text0": int(r["text_greedy"])})
    for r in csv.DictReader(open(os.path.join(GATE, "answers_blind.csv"))):
        task, trial = r["game"].split("/")[1:3]
        games.append({"key": (task, trial), "set": "blind" + r["chunk"], "group": r["group"], "source": r["game"],
                      "task_folder": task, "type": r["type"], "message": "blind:" + r["message"], "goal": r["goal"],
                      "latent0": int(r["latent_greedy"]), "text0": int(r["text_greedy"])})
    assert len({g["key"] for g in games}) == len(games) == 1064, len(games)
    return games


def training_pairs():
    """(goal row, thought row, mismatch, kind) over the training games, and the games. Seeded by SEED."""
    held = {g["key"][1] for g in evaluation_games()}
    eto = []
    for g in json.load(open(TRAIN_FILE)):
        c = g["conversations"]
        folder, trial = g["game_file"].rstrip("/").split("/")[-2:]
        if trial in held:
            continue
        p = folder.split("-")
        eto.append({"goal": re.search(r"Your task is to: (.*)", c[2]["value"]).group(1).strip(),
                    "th": c[3]["value"].split("Action:")[0].strip(), "type": p[0],
                    "obj": p[1].lower().replace("sliced", ""), "recep": p[3].lower(), "folder": folder})
    rng = np.random.default_rng(SEED)
    by_type, by_obj = {}, {}
    for i, e in enumerate(eto):
        by_type.setdefault(e["type"], []).append(i)
        by_obj.setdefault(e["obj"], []).append(i)
    pairs = []
    for i, e in enumerate(eto):
        pairs.append((i, i, 0, "match"))
        a = [j for j in by_type[e["type"]] if eto[j]["obj"] != e["obj"]]
        rc = [j for j in a if eto[j]["recep"] == e["recep"]]
        pairs.append((int(rng.choice(rc or a)), i, 1, "other object"))
        b = [j for j in by_obj[e["obj"]] if eto[j]["type"] != e["type"] and "two" not in eto[j]["type"] and "two" not in e["type"]]
        if b:
            rc = [j for j in b if eto[j]["recep"] == e["recep"]]
            pairs.append((int(rng.choice(rc or b)), i, 1, "other task type"))
        j = int(rng.integers(len(eto)))
        if eto[j]["folder"] != e["folder"]:
            pairs.append((j, i, 1, "random"))
    return eto, pairs, rng


def fit():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    assert not os.path.exists(MODEL_FILE), f"{MODEL_FILE} exists and is frozen; this script does not overwrite it"
    eto, pairs, rng = training_pairs()
    eg, et = embed([e["goal"] for e in eto]), embed([e["th"] for e in eto])
    P = np.array([(a, b, y) for a, b, y, _ in pairs])
    kind = np.array([k for *_, k in pairs])
    X, y = features(eg[P[:, 0]], et[P[:, 1]]), P[:, 2]
    folders = np.array([eto[b]["folder"] for b in P[:, 1]])
    ids = np.unique(folders)
    held = set(rng.choice(ids, len(ids) // 5, replace=False))
    cal = np.array([f in held for f in folders])
    sc = StandardScaler().fit(X[~cal])
    best = None
    for C in CS:
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(X[~cal]), y[~cal])
        s = clf.predict_proba(sc.transform(X[cal]))[:, 1]
        auc = roc_auc_score(y[cal], s)
        print(f"  C={C}: AUROC on the held-out pairs {auc:.4f}")
        if best is None or auc > best[0]:
            best = (auc, C, clf, s)
    auc, C, clf, s = best
    true = s[y[cal] == 0]
    cut = float(np.quantile(true, 1 - CUT))
    by_kind = {k: round(float(roc_auc_score(np.r_[np.zeros(len(true)), np.ones((kind[cal] == k).sum())],
                                             np.r_[true, s[kind[cal] == k]])), 4) for k in ("other object", "other task type", "random")}
    info = {"encoder": ENCODER, "revision": REVISION, "instruct": INSTRUCT, "seed": SEED, "cut_share_of_true_pairs": CUT,
            "max_tokens": MAX_TOKENS, "batch": BATCH, "training_games": len(eto), "pairs": len(pairs),
            "held_out_pairs": int(cal.sum()), "held_out_true_pairs": int(len(true)), "C": C,
            "auroc_held_out": round(float(auc), 4), "auroc_by_mismatch": by_kind,
            "auroc_plain_cosine": round(float(roc_auc_score(y[cal], -(eg[P[cal, 0]] * et[P[cal, 1]]).sum(1))), 4)}
    np.savez(MODEL_FILE, mean=sc.mean_.astype(np.float64), scale=sc.scale_.astype(np.float64),
             coef=clf.coef_[0].astype(np.float64), intercept=np.float64(clf.intercept_[0]), cut=np.float64(cut),
             info=np.array(json.dumps(info)))
    print(json.dumps(info, indent=1))
    print(f"cut {cut:.6f}\nwrote {MODEL_FILE}\nSHA-256 {sha256(MODEL_FILE)}")


def plan0():
    """The saved verifier on the plan-0 greedy plays (the games the idea was found on)."""
    sys.path.insert(0, HERE)
    import gate_check as GC
    R = "results_alfworld"
    LAT, TXT = "alfworld-4b-nogoal-latent-s1-500", "alfworld-4b-nogoal-text-s1-500"
    lat, txt = {}, {}
    for s in ("seen", "unseen", "blind0", "blind1", "blind2"):
        for k, v in GC.plays(os.path.join(R, LAT, s, "latent")).items():
            lat[tuple(k.split("/")[-3:-1])] = v
        for k, v in GC.plays(os.path.join(R, TXT, s, "text")).items():
            txt[tuple(k.split("/")[-3:-1])] = v
    games = evaluation_games()
    m = load()
    sl = mismatch(m, [g["goal"] for g in games], [thought_of(lat[g["key"]][1]) for g in games])
    st = mismatch(m, [g["goal"] for g in games], [thought_of(txt[g["key"]][1]) for g in games])
    L, T = np.array([g["latent0"] for g in games]), np.array([g["text0"] for g in games])
    f = sl > m["cut"]
    print(f"plan 0, {len(games)} games: flags {f.sum()} latent first thoughts ({100 * f.mean():.1f}%) and {(st > m['cut']).sum()} text ones; "
          f"on the flagged games latent won {L[f].sum()}, text won {T[f].sum()}; only text {((T == 1) & (L == 0) & f).sum()}, "
          f"only latent {((L == 1) & (T == 0) & f).sum()}; gate {np.where(f, T, L).sum()} of {len(games)} (latent {L.sum()}, text {T.sum()})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fit", "plan0"])
    a = ap.parse_args()
    {"fit": fit, "plan0": plan0}[a.stage]()
