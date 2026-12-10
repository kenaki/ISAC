#!/usr/bin/env python
"""Test of the frozen readback verifier (readback_verifier.py) on fresh messages: plan 1 of the 1,064 games.
The rules were written in docs/switch-gate-notes.md before any plan-1 game was played (2026-12-08).

  flag    reads the latent actor's first thought with plan 1 as the message (one-step plays of all 1,064
          games, readback_run.sh thoughts), scores each against the game's goal with the saved verifier and
          writes results/alfworld-4b-gate/readback_p1_flags.csv. It never overwrites that file. It also makes
          the folders the flagged games are played from:
            external/alfworld_data/json_2.1.1/isac_blind/blindrb_<set>/<task folder>/<trial>/  (links)
  score   reads the full plays of the flagged games (both channels, readback_run.sh play) and writes
          results/alfworld-4b-gate/readback_p1.json.
            primary    exact two-sided sign test on the flagged games: only text won against only latent won
            also       games the gate adds over always latent (only text - only latent) as points of 1,064;
                       one game per message; the games the verifier did not flag with plan 0; and, on those,
                       the latent actor with plan 1 (flagged) against the same game with plan 0 (not flagged)
          Not measured: the gate against always text with plan 1. The games that are not flagged are not played.

Run in the container from interlat/:
  python /work/ISAC/scripts/alfworld/readback_test.py flag      (GPU for the encoder, 1 minute)
  python /work/ISAC/scripts/alfworld/readback_test.py score     (no GPU)
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gate_check as GC  # noqa: E402
import readback_verifier as V  # noqa: E402

GAMES = os.path.join(V.ISAC, "external", "alfworld_data", "json_2.1.1")
FLAGS = os.path.join(V.GATE, "readback_p1_flags.csv")
OUT = os.path.join(V.GATE, "readback_p1.json")
ROOT = "results_alfworld/readback_p1"
LAT, TXT = "alfworld-4b-nogoal-latent-s1-500", "alfworld-4b-nogoal-text-s1-500"
SETS = ("seen", "unseen", "blind0", "blind1", "blind2")
FIELDS = ["task_folder", "trial", "set", "group", "type", "message", "goal", "latent0", "text0", "score0", "flag0",
          "score", "flag", "thought"]


def by_key(folder):
    return {tuple(k.split("/")[-3:-1]): v for k, v in GC.plays(folder).items()}


def flag():
    assert not os.path.exists(FLAGS), f"{FLAGS} exists and is frozen; this script does not overwrite it"
    games = V.evaluation_games()
    one, zero = {}, {}
    for s in SETS:
        one.update(by_key(os.path.join(ROOT, "thoughts", LAT, s, "latent")))
        zero.update(by_key(os.path.join("results_alfworld", LAT, s, "latent")))
    missing = [g["key"] for g in games if g["key"] not in one]
    assert not missing, f"{len(missing)} games have no one-step play yet, e.g. {missing[:3]}"
    m = V.load()
    goals = [g["goal"] for g in games]
    th1 = [V.thought_of(one[g["key"]][1]) for g in games]
    assert all(th1), "a one-step play has no reply"
    s1 = V.mismatch(m, goals, th1)
    s0 = V.mismatch(m, goals, [V.thought_of(zero[g["key"]][1]) for g in games])
    cut = float(m["cut"])
    with open(FLAGS, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for g, a, b, t in zip(games, s0, s1, th1):
            w.writerow({"task_folder": g["key"][0], "trial": g["key"][1], "set": g["set"], "group": g["group"], "type": g["type"],
                        "message": g["message"], "goal": g["goal"], "latent0": g["latent0"], "text0": g["text0"],
                        "score0": f"{a:.6f}", "flag0": int(a > cut), "score": f"{b:.6f}", "flag": int(b > cut), "thought": t})
    f1, f0 = s1 > cut, s0 > cut
    print(f"verifier {V.sha256(V.MODEL_FILE)[:16]}, cut {cut:.6f}")
    print(f"plan 1: {f1.sum()} of {len(games)} latent first thoughts flagged ({100 * f1.mean():.1f}%); with plan 0 it was {f0.sum()}; "
          f"flagged with both plans {(f1 & f0).sum()}")
    made = 0
    for s in SETS:
        sub = [g for g, x in zip(games, f1) if x and g["set"] == s]
        print(f"  {s:7s} {len(sub):3d} flagged of {sum(g['set'] == s for g in games)}; messages {len({g['message'] for g in sub})}")
        for g in sub:
            src = os.path.join(GAMES, g["source"])
            dst = os.path.join(GAMES, "isac_blind", "blindrb_" + s, *g["key"])
            os.makedirs(dst, exist_ok=True)
            for fn in os.listdir(src):
                link = os.path.join(dst, fn)
                if not os.path.lexists(link):
                    os.symlink(os.path.relpath(os.path.realpath(os.path.join(src, fn)), dst), link)
                    made += 1
                assert os.path.exists(link), link
    print(f"wrote {FLAGS}\nSHA-256 {V.sha256(FLAGS)}\n{made} links made below {GAMES}/isac_blind/blindrb_<set>; "
          f"{2 * int(f1.sum())} plays to run")


def rate(x):
    return round(100 * float(np.mean(x)), 1) if len(x) else None


def score():
    rows = [r for r in csv.DictReader(open(FLAGS))]
    fl = [r for r in rows if r["flag"] == "1"]
    lat, txt = {}, {}
    for s in SETS:
        lat.update(by_key(os.path.join(ROOT, "plays", LAT, "blindrb_" + s, "latent")))
        txt.update(by_key(os.path.join(ROOT, "plays", TXT, "blindrb_" + s, "text")))
    keys = [(r["task_folder"], r["trial"]) for r in fl]
    missing = [k for k in keys if k not in lat or k not in txt]
    if missing:
        print(f"NOT COMPLETE: {len(missing)} of {len(fl)} flagged games lack a play; what follows covers the rest")
    done = [(r, k) for r, k in zip(fl, keys) if k in lat and k in txt]
    L = np.array([lat[k][0] for _, k in done])
    T = np.array([txt[k][0] for _, k in done])
    same = sum(V.thought_of(lat[k][1]) == r["thought"] for r, k in done)

    def part(pick, name):
        i = np.array([bool(pick(r)) for r, _ in done])
        to, lo = int(((T == 1) & (L == 0) & i).sum()), int(((L == 1) & (T == 0) & i).sum())
        d = {"games": int(i.sum()), "latent_won": int(L[i].sum()), "text_won": int(T[i].sum()), "latent_pct": rate(L[i]),
             "text_pct": rate(T[i]), "only_text": to, "only_latent": lo, "both": int(((L == 1) & (T == 1) & i).sum()),
             "neither": int(((L == 0) & (T == 0) & i).sum()), "sign_test_p": round(GC.sign_test(to, lo), 4)}
        print(f"  {name:34s} {d['games']:4d} games: latent won {d['latent_won']:3d}, text won {d['text_won']:3d}; only text {to:3d}, "
              f"only latent {lo:3d}, both {d['both']:3d}, neither {d['neither']:3d}; sign test p = {d['sign_test_p']:.4f}")
        return d

    out = {"verifier_sha256": V.sha256(V.MODEL_FILE), "flags_sha256": V.sha256(FLAGS), "games": len(rows),
           "flagged": len(fl), "flagged_pct": round(100 * len(fl) / len(rows), 1), "played": len(done),
           "flagged_with_plan0_too": sum(r["flag0"] == "1" for r in fl),
           "first_thought_same_in_full_play": same, "complete": not missing}
    print(f"plan 1: {len(fl)} of {len(rows)} games flagged ({out['flagged_pct']}%), {len(done)} played on both channels; "
          f"the full play's first thought is the flagged one in {same}")
    out["primary"] = part(lambda r: True, "all flagged games (primary)")
    p = out["primary"]
    out["primary"]["passed"] = bool(p["only_text"] > p["only_latent"] and p["sign_test_p"] < 0.05)
    out["gate_minus_always_latent_points"] = round(100 * (p["only_text"] - p["only_latent"]) / len(rows), 2)
    first = {}
    for r, k in done:
        first.setdefault(r["message"], k)
    out["one_game_per_message"] = part(lambda r: first[r["message"]] == (r["task_folder"], r["trial"]), "one game per message")
    out["not_flagged_with_plan0"] = part(lambda r: r["flag0"] == "0", "not flagged with plan 0")
    out["flagged_with_plan0"] = part(lambda r: r["flag0"] == "1", "flagged with plan 0 too")
    out["by_group"] = {g: part(lambda r, g=g: r["group"] == g, g) for g in ("unseen", "seen", "validation", "left_out_train", "valid_train")}
    new = np.array([r["flag0"] == "0" for r, _ in done])
    L0 = np.array([int(r["latent0"]) for r, _ in done])
    T0 = np.array([int(r["text0"]) for r, _ in done])
    worse, better = int(((L0 == 1) & (L == 0) & new).sum()), int(((L0 == 0) & (L == 1) & new).sum())
    out["same_game_plan0_vs_plan1"] = {
        "games": int(new.sum()), "latent_plan0_pct": rate(L0[new]), "latent_plan1_pct": rate(L[new]),
        "text_plan0_pct": rate(T0[new]), "text_plan1_pct": rate(T[new]),
        "latent_lost_with_plan1_only": worse, "latent_lost_with_plan0_only": better, "sign_test_p": round(GC.sign_test(worse, better), 4)}
    c = out["same_game_plan0_vs_plan1"]
    print(f"  same games, flagged with plan 1 and not with plan 0 ({c['games']}): latent {c['latent_plan0_pct']}% with plan 0, "
          f"{c['latent_plan1_pct']}% with plan 1 (won with plan 0 only {worse}, with plan 1 only {better}, p = {c['sign_test_p']:.4f}); "
          f"text {c['text_plan0_pct']}% and {c['text_plan1_pct']}%")
    print(f"primary test: only text {p['only_text']} against only latent {p['only_latent']}, p = {p['sign_test_p']:.4f} -> "
          f"{'PASSED' if p['passed'] else 'not passed'}; the gate is {out['gate_minus_always_latent_points']:+.2f} points of "
          f"{len(rows)} games over always latent")
    out["flagged_games"] = [{"task_folder": k[0], "trial": k[1], "set": r["set"], "group": r["group"], "goal": r["goal"],
                             "flag0": int(r["flag0"]), "latent": int(lat[k][0]), "text": int(txt[k][0]), "thought": r["thought"][:200]}
                            for r, k in done]
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["flag", "score"])
    {"flag": flag, "score": score}[ap.parse_args().stage]()
