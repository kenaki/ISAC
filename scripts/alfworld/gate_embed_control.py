#!/usr/bin/env python
"""Two looks at the 790 blind games that were NOT in the plan fixed before the plays (docs/switch-gate-notes.md,
2026-12-07). Both were chosen after the planned results were read, so they are leads, not tests.

  1. plan-state arm   gate_embed.py's second arm "plan state, logistic" came out highest in view 1. The script
                      runs the shuffle control only for its main arm; this runs the same control for the plan
                      state (the same vectors handed to other messages, 40 shuffles) and splits its result by
                      set and by task type.
  2. object readback  the earlier form of the check gate (2026-12-07, before the frozen rule): latent first; send
                      text when the latent actor's first thought does not name the goal object. The object is
                      read from the task folder's name (knife also matches knives). Greedy plays of the 790.

Run in the container from interlat/, no GPU, after gate_check.py and gate_embed.py (about 6 minutes):
  python /work/ISAC/scripts/alfworld/gate_embed_control.py
Writes results/alfworld-4b-gate/gate_embed_control.json.
"""
import csv
import json
import os
import re
import sys
import types

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_rule  # noqa: E402
import gate_check as GC  # noqa: E402
import gate_embed as G  # noqa: E402

RESULTS = "results_alfworld"
LATENT, TEXT = "alfworld-4b-nogoal-latent-s1-500", "alfworld-4b-nogoal-text-s1-500"


def plan_state(shuffles=40):
    a = types.SimpleNamespace(
        answers=f"{G.GATE}/answers.csv", answers_blind=f"{G.GATE}/answers_blind.csv", flags=f"{G.GATE}/check_flags.csv",
        features=f"{G.GATE}/features.csv", vectors="data/alfworld/gate/features.npz",
        features_blind=f"{G.GATE}/features_blind.csv", vectors_blind="data/alfworld/gate/features_blind.npz", st="")
    d, X = G.load(a)
    best = max(d["L"].mean(), d["T"].mean())
    lat, _, ms = G.crossfit("logistic", X["plan state"], 32, d, 20)
    real = 100 * (G.won(lat, d).mean() - best)
    sh = []
    for s in range(shuffles):
        l2, _, _ = G.crossfit("logistic", X["plan state"], 32, d, 5, seed=1000 + s, shuffle=True)
        sh.append(100 * (G.won(l2, d).mean() - best))
    sh = np.array(sh)
    p = float((np.sum(sh >= real) + 1) / (len(sh) + 1))
    print(f"plan state, logistic, view 1: gain {real:+.2f}; on shuffled inputs {sh.mean():+.2f} +- {sh.std():.2f} "
          f"(highest {sh.max():+.2f}) over {len(sh)} shuffles; p(shuffled >= real) = {p:.3f}; sent to text {100 * (1 - lat.mean()):.1f}%", flush=True)
    out = {"gain": round(real, 2), "shuffled_mean": round(float(sh.mean()), 2), "shuffled_sd": round(float(sh.std()), 2),
           "shuffled_max": round(float(sh.max()), 2), "p": round(p, 3), "margins": {str(m): ms.count(m) for m in G.MARGINS},
           "by_set": {}, "by_type": {}}
    for s in ("unseen", "seen", "blind", "validation", "left_out_train", "valid_train"):
        rows = np.flatnonzero((d["set"] == s) | (d["group"] == s))
        L, T, g = int(d["L"][rows].sum()), int(d["T"][rows].sum()), float(G.won(lat, d)[rows].sum())
        out["by_set"][s] = {"games": len(rows), "latent": L, "text": T, "gate": round(g, 1),
                            "sent_text_pct": round(100 * float(1 - lat[rows].mean()), 1),
                            "gain": round(100 * (g - max(L, T)) / len(rows), 2)}
        print(f"    {s:15s} {len(rows):4d} games: latent {L}, text {T}, gate {g:.1f}; sent to text "
              f"{100 * (1 - lat[rows].mean()):.0f}%; gain over the better channel {100 * (g - max(L, T)) / len(rows):+.1f}", flush=True)
    for t in sorted(set(d["type"])):
        rows = np.flatnonzero(d["type"] == t)
        out["by_type"][t] = {"games": len(rows), "latent": round(100 * float(d["L"][rows].mean()), 1),
                             "text": round(100 * float(d["T"][rows].mean()), 1),
                             "gate": round(100 * float(G.won(lat, d)[rows].mean()), 1),
                             "sent_text_pct": round(100 * float(1 - lat[rows].mean()), 1)}
        print(f"    {t:32s} {len(rows):4d} games: latent {out['by_type'][t]['latent']:.0f}%, text {out['by_type'][t]['text']:.0f}%, "
              f"gate {out['by_type'][t]['gate']:.0f}%; sent to text {out['by_type'][t]['sent_text_pct']:.0f}%", flush=True)
    return out


def letters(s):
    return re.sub(r"[^a-z]+", "", s.lower())


def names(obj, thought):
    forms = {obj}
    if obj.endswith("fe"):
        forms.add(obj[:-2] + "ves")
    return any(f in thought for f in forms)


def object_readback():
    listed = list(csv.DictReader(open(os.path.join(G.GATE, "blind_games.csv"))))
    pl, pt = {}, {}
    for c in sorted({r["chunk"] for r in listed}):
        pl.update(GC.plays(os.path.join(RESULTS, LATENT, f"blind{c}", "latent")))
        pt.update(GC.plays(os.path.join(RESULTS, TEXT, f"blind{c}", "text")))
    rows = []
    for r in listed:
        game = f"isac_blind/blind{r['chunk']}/{r['game'].split('/', 1)[1]}/game.tw-pddl"
        obj = r["task_folder"].split("-")[1].lower()
        obj = obj[:-6] if obj.endswith("sliced") else obj
        thought = check_rule.first_thought(pl[game][1])
        rows.append({"qid": r["qid"], "object": obj, "L": pl[game][0], "T": pt[game][0],
                     "named": names(obj, letters(thought)),
                     "text_named": names(obj, letters(check_rule.first_thought(pt[game][1]))), "thought": thought[:160]})
    miss = [x for x in rows if not x["named"]]
    n, L, T = len(rows), sum(x["L"] for x in rows), sum(x["T"] for x in rows)
    to = sum(1 for x in miss if x["T"] and not x["L"])
    lo = sum(1 for x in miss if x["L"] and not x["T"])
    gate = sum(x["L"] if x["named"] else x["T"] for x in rows)
    p = float(binomtest(to, to + lo, 0.5).pvalue) if to + lo else 1.0
    print(f"object readback, {n} blind games: the latent actor's first thought does not name the goal object in {len(miss)} "
          f"({100 * len(miss) / n:.1f}%); there latent won {sum(x['L'] for x in miss)}, text won {sum(x['T'] for x in miss)}; "
          f"text only {to}, latent only {lo}, sign test p = {p:.3f}", flush=True)
    print(f"    gate {gate} of {n} = {100 * gate / n:.1f}% ({100 * (gate - L) / n:+.1f} over always latent, "
          f"{100 * (gate - max(L, T)) / n:+.1f} over the better channel); the text actor's first thought misses the object in "
          f"{sum(1 for x in rows if not x['text_named'])} games", flush=True)
    for x in miss:
        print(f"    {x['qid']} {x['object']:12s} latent {x['L']} text {x['T']} | {x['thought'][:110]!r}")
    return {"games": n, "missed": len(miss), "latent_won": sum(x["L"] for x in miss), "text_won": sum(x["T"] for x in miss),
            "text_only": to, "latent_only": lo, "sign_test_p": round(p, 4), "gate_wins": gate,
            "gain_over_latent": round(100 * (gate - L) / n, 2), "gain_over_better": round(100 * (gate - max(L, T)) / n, 2),
            "missed_games": [{k: x[k] for k in ("qid", "object", "L", "T", "thought")} for x in miss]}


if __name__ == "__main__":
    out = {"note": "not in the plan fixed before the plays; chosen after the planned results were read",
           "object_readback": object_readback(), "plan_state": plan_state()}
    path = os.path.join(G.GATE, "gate_embed_control.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"wrote {path}")
