#!/usr/bin/env python
"""Repair-and-retry test on the games the frozen readback verifier flagged with plan 1 (readback_test.py).
The rules were written in docs/switch-gate-notes.md before any of these plays was run (2026-12-08).

Question: on a flagged game the text actor wins more often than the latent actor (47 against 27 of 98). Is that
because the goal did not arrive through the latent message, or because the text actor is another model and any
second attempt would help? All new plays use the latent actor only (checkpoint 500, greedy, seed 0, 20 steps):

  flagged games (98)     plan 1 + the goal line left in the prompt   "goal shown"   new
                         plan 2, goal hidden                          "retry"        new
                         plan 1, goal hidden                          known: readback_p1 plays
  control games (98)     plan 1, goal hidden and goal shown                          new
                         unflagged with plan 1, drawn here, matched on group and task type

  pick    draws the control games with a fixed seed, writes results/alfworld-4b-gate/repair_control.csv (never
          overwritten) and links their folders: external/alfworld_data/json_2.1.1/isac_blind/blindrc_<set>/...
  score   reads the plays and writes results/alfworld-4b-gate/repair_test.json
            test 1   exact two-sided sign test on the flagged games: won only with the goal shown against won
                     only without it
            test 2   (gain from showing the goal on the flagged games) - (the same on the control games), 95%
                     bootstrap interval over task folders; passed if above 0 with an interval that excludes 0
            also     retry against plan 1, goal shown against retry, goal shown against the text actor, one game
                     per message, the splits, and how many first thoughts the verifier still flags

Run in the container from interlat/:
  python /work/ISAC/scripts/alfworld/repair_test.py pick      (no GPU)
  python /work/ISAC/scripts/alfworld/repair_test.py score     (GPU for the encoder, 1 minute; --no_verifier skips it)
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
FLAGS_SHA = "53ef4f164dc33ec92aef48ef73dd6f2b405a3f3c5e0e12d4d8766f2fb2de4097"
CONTROL = os.path.join(V.GATE, "repair_control.csv")
OUT = os.path.join(V.GATE, "repair_test.json")
OLD = "results_alfworld/readback_p1/plays"
ROOT = "results_alfworld/repair"
LAT, TXT = "alfworld-4b-nogoal-latent-s1-500", "alfworld-4b-nogoal-text-s1-500"
SHOWN = LAT + "-goalvisible"
SETS = ("seen", "unseen", "blind0", "blind1", "blind2")
SEED, REPS = 20261208, 10000
FIELDS = ["task_folder", "trial", "set", "group", "type", "message", "goal", "latent0", "text0", "flag0", "score", "thought"]


def by_key(folder):
    return {tuple(k.split("/")[-3:-1]): v for k, v in GC.plays(folder).items()}


def arm(root, tag, prefix, variant="latent"):
    out = {}
    for s in SETS:
        out.update(by_key(os.path.join(root, tag, prefix + s, variant)))
    return out


def flag_rows():
    assert V.sha256(FLAGS) == FLAGS_SHA, "the frozen flag list has changed"
    return list(csv.DictReader(open(FLAGS)))


def pick():
    assert not os.path.exists(CONTROL), f"{CONTROL} exists and is frozen; this script does not overwrite it"
    rows = flag_rows()
    source = {g["key"]: g["source"] for g in V.evaluation_games()}
    need, pool = {}, {}
    for r in rows:
        cell = (r["group"], r["type"])
        if r["flag"] == "1":
            need[cell] = need.get(cell, 0) + 1
        else:
            pool.setdefault(cell, []).append(r)
    rng = np.random.default_rng(SEED)
    chosen = []
    for cell in sorted(need):
        cand = sorted(pool[cell], key=lambda r: (r["task_folder"], r["trial"]))
        assert len(cand) >= need[cell], cell
        chosen += [cand[i] for i in sorted(rng.choice(len(cand), need[cell], replace=False))]
    with open(CONTROL, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(chosen)
    made = 0
    for r in chosen:
        key = (r["task_folder"], r["trial"])
        src = os.path.join(GAMES, source[key])
        dst = os.path.join(GAMES, "isac_blind", "blindrc_" + r["set"], *key)
        os.makedirs(dst, exist_ok=True)
        for fn in os.listdir(src):
            link = os.path.join(dst, fn)
            if not os.path.lexists(link):
                os.symlink(os.path.relpath(os.path.realpath(os.path.join(src, fn)), dst), link)
                made += 1
            assert os.path.exists(link), link
    n_fl = sum(need.values())
    print(f"flagged games {n_fl} in {len(need)} cells (group x task type); control games drawn {len(chosen)}, seed {SEED}")
    for s in SETS:
        print(f"  {s:7s} flagged {sum(r['flag'] == '1' and r['set'] == s for r in rows):3d}   control {sum(r['set'] == s for r in chosen):3d}")
    print(f"  control games the verifier flagged with plan 0: {sum(r['flag0'] == '1' for r in chosen)}; "
          f"distinct messages {len({r['message'] for r in chosen})}")
    print(f"wrote {CONTROL}\nSHA-256 {V.sha256(CONTROL)}\n{made} links made below {GAMES}/isac_blind/blindrc_<set>; "
          f"{2 * n_fl + 2 * len(chosen)} plays to run")


def pct(x):
    return round(100 * float(np.mean(x)), 1) if len(x) else None


def pair(a, b, pick_=None):
    """Arm a against arm b on the same games: wins and the exact sign test on the games only one of them won."""
    i = np.ones(len(a), bool) if pick_ is None else np.asarray(pick_, bool)
    oa, ob = int(((a == 1) & (b == 0) & i).sum()), int(((b == 1) & (a == 0) & i).sum())
    return {"games": int(i.sum()), "a_won": int(a[i].sum()), "b_won": int(b[i].sum()), "a_pct": pct(a[i]), "b_pct": pct(b[i]),
            "only_a": oa, "only_b": ob, "sign_test_p": round(GC.sign_test(oa, ob), 4)}


def say(name, d, a="a", b="b"):
    print(f"  {name:44s} {d['games']:3d} games: {a} won {d['a_won']:3d} ({d['a_pct']}%), {b} won {d['b_won']:3d} ({d['b_pct']}%); "
          f"only {a} {d['only_a']:3d}, only {b} {d['only_b']:3d}; sign test p = {d['sign_test_p']:.4f}")
    return d


def score(verifier=True):
    rows = flag_rows()
    fl = [r for r in rows if r["flag"] == "1"]
    ct = list(csv.DictReader(open(CONTROL)))
    kf = [(r["task_folder"], r["trial"]) for r in fl]
    kc = [(r["task_folder"], r["trial"]) for r in ct]
    assert not set(kf) & set(kc) and all(r["flag"] == "0" for r in rows if (r["task_folder"], r["trial"]) in set(kc))
    arms = {"hidden": arm(OLD, LAT, "blindrb_"), "text": arm(OLD, TXT, "blindrb_", "text"),
            "shown": arm(os.path.join(ROOT, "p1"), SHOWN, "blindrb_"), "retry": arm(os.path.join(ROOT, "p2"), LAT, "blindrb_"),
            "c_hidden": arm(os.path.join(ROOT, "p1"), LAT, "blindrc_"), "c_shown": arm(os.path.join(ROOT, "p1"), SHOWN, "blindrc_")}
    lack = {n: sum(k not in arms[n] for k in (kc if n.startswith("c_") else kf)) for n in arms}
    complete = not any(lack.values())
    if not complete:
        print(f"NOT COMPLETE, games without a play per arm: {lack}; what follows covers the games every arm has played")
    keep_f = [i for i, k in enumerate(kf) if all(k in arms[n] for n in ("hidden", "text", "shown", "retry"))]
    keep_c = [i for i, k in enumerate(kc) if all(k in arms[n] for n in ("c_hidden", "c_shown"))]
    fl, kf = [fl[i] for i in keep_f], [kf[i] for i in keep_f]
    ct, kc = [ct[i] for i in keep_c], [kc[i] for i in keep_c]
    H, T, S, R = (np.array([arms[n][k][0] for k in kf]) for n in ("hidden", "text", "shown", "retry"))
    CH, CS = (np.array([arms[n][k][0] for k in kc]) for n in ("c_hidden", "c_shown"))
    out = {"flags_sha256": V.sha256(FLAGS), "control_sha256": V.sha256(CONTROL), "games": len(rows),
           "flagged": len(kf), "control": len(kc), "complete": complete, "missing_plays": lack}
    print(f"flagged games {len(kf)}, control games {len(kc)}; all plays: latent actor, checkpoint 500, greedy")

    print("flagged games")
    t1 = say("TEST 1: goal shown against goal hidden", pair(S, H), "shown", "hidden")
    t1["passed"] = bool(t1["only_a"] > t1["only_b"] and t1["sign_test_p"] < 0.05)
    out["test1_goal_shown_vs_hidden"] = t1
    out["repair_gate_minus_always_latent_points"] = round(100 * (t1["only_a"] - t1["only_b"]) / len(rows), 2)
    first = {}
    for r, k in zip(fl, kf):
        first.setdefault(r["message"], k)
    one = [first[r["message"]] == k for r, k in zip(fl, kf)]
    out["test1_one_game_per_message"] = say("  one game per message", pair(S, H, one), "shown", "hidden")
    out["retry_plan2_vs_plan1"] = say("retry: plan 2 against plan 1, goal hidden", pair(R, H), "plan 2", "plan 1")
    out["goal_shown_vs_retry"] = say("goal shown (plan 1) against retry (plan 2)", pair(S, R), "shown", "retry")
    out["goal_shown_vs_text_actor"] = say("goal shown against the text actor (plan 1)", pair(S, T), "shown", "text")
    out["text_actor_vs_retry"] = say("text actor (plan 1) against retry (plan 2)", pair(T, R), "text", "retry")
    out["by_plan0_flag"] = {n: say(f"  {n}", pair(S, H, [r["flag0"] == v for r in fl]), "shown", "hidden")
                            for n, v in (("flagged with plan 0 too", "1"), ("not flagged with plan 0", "0"))}
    out["by_group"] = {g: say(f"  group {g}", pair(S, H, [r["group"] == g for r in fl]), "shown", "hidden")
                       for g in ("unseen", "seen", "validation", "left_out_train", "valid_train")}
    out["by_type"] = {t: say(f"  {t}", pair(S, H, [r["type"] == t for r in fl]), "shown", "hidden")
                      for t in sorted({r["type"] for r in fl})}
    out["by_type_retry"] = {t: pair(R, H, [r["type"] == t for r in fl]) for t in sorted({r["type"] for r in fl})}

    print("control games (unflagged with plan 1)")
    out["control_goal_shown_vs_hidden"] = say("goal shown against goal hidden", pair(CS, CH), "shown", "hidden")
    same = sum(V.thought_of(arms["c_hidden"][k][1]) == r["thought"] for r, k in zip(ct, kc))
    out["control_first_thought_same_as_frozen"] = same

    # test 2: the gain from showing the goal on the flagged games minus the same on the control games
    df, dc = (S - H).astype(float), (CS - CH).astype(float)
    delta = 100 * (df.mean() - dc.mean())
    rng = np.random.default_rng(0)

    def clusters(rs):
        names = sorted({r["task_folder"] for r in rs})
        return names, {n: np.array([i for i, r in enumerate(rs) if r["task_folder"] == n]) for n in names}

    (nf, rf), (nc, rc) = clusters(fl), clusters(ct)
    bs = []
    for _ in range(REPS):
        i = np.concatenate([rf[n] for n in rng.choice(nf, len(nf))])
        j = np.concatenate([rc[n] for n in rng.choice(nc, len(nc))])
        bs.append(100 * (df[i].mean() - dc[j].mean()))
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    both = np.concatenate([df, dc])
    perm = [abs(p[:len(df)].mean() - p[len(df):].mean()) for p in (rng.permutation(both) for _ in range(REPS))]
    out["test2_flagged_minus_control"] = {
        "gain_flagged_points": round(100 * df.mean(), 1), "gain_control_points": round(100 * dc.mean(), 1),
        "difference_points": round(delta, 1), "range95": [round(lo, 1), round(hi, 1)], "task_folders": [len(nf), len(nc)],
        "permutation_p": round(float((np.sum(np.array(perm) >= abs(delta) / 100 - 1e-12) + 1) / (REPS + 1)), 4),
        "passed": bool(delta > 0 and lo > 0)}
    t2 = out["test2_flagged_minus_control"]
    print(f"  TEST 2: gain from showing the goal, flagged {t2['gain_flagged_points']:+.1f} points, control {t2['gain_control_points']:+.1f}; "
          f"difference {t2['difference_points']:+.1f} [{lo:+.1f}, {hi:+.1f}] (bootstrap over task folders), permutation p = {t2['permutation_p']:.4f}")
    print(f"  the control play's first thought is the frozen one-step thought in {same} of {len(kc)}")

    if verifier:
        m = V.load()
        cut = float(m["cut"])
        goals = [r["goal"] for r in fl]
        for n in ("shown", "retry"):
            s = V.mismatch(m, goals, [V.thought_of(arms[n][k][1]) for k in kf])
            out[f"first_thought_still_flagged_{n}"] = int((s > cut).sum())
        sc = V.mismatch(m, [r["goal"] for r in ct], [V.thought_of(arms["c_shown"][k][1]) for k in kc])
        out["control_first_thought_flagged_shown"] = int((sc > cut).sum())
        print(f"  verifier on the first thought of the new plays: flagged games still flagged with the goal shown "
              f"{out['first_thought_still_flagged_shown']}, with plan 2 {out['first_thought_still_flagged_retry']} of {len(kf)}; "
              f"control games flagged with the goal shown {out['control_first_thought_flagged_shown']} of {len(kc)}")

    out["both_tests_passed"] = bool(t1["passed"] and t2["passed"])
    print(f"test 1 {'PASSED' if t1['passed'] else 'not passed'} (only shown {t1['only_a']}, only hidden {t1['only_b']}, p = {t1['sign_test_p']:.4f}); "
          f"test 2 {'PASSED' if t2['passed'] else 'not passed'}; repair gate {out['repair_gate_minus_always_latent_points']:+.2f} points of "
          f"{len(rows)} games over always latent")
    out["flagged_games"] = [{"task_folder": k[0], "trial": k[1], "set": r["set"], "group": r["group"], "type": r["type"], "goal": r["goal"],
                             "flag0": int(r["flag0"]), "hidden": int(h), "shown": int(s), "retry": int(x), "text": int(t)}
                            for r, k, h, s, x, t in zip(fl, kf, H, S, R, T)]
    out["control_games"] = [{"task_folder": k[0], "trial": k[1], "set": r["set"], "group": r["group"], "type": r["type"], "goal": r["goal"],
                             "hidden": int(h), "shown": int(s)} for r, k, h, s in zip(ct, kc, CH, CS)]
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pick", "score"])
    ap.add_argument("--no_verifier", action="store_true", help="score: skip the verifier on the new first thoughts (no GPU needed)")
    a = ap.parse_args()
    pick() if a.stage == "pick" else score(not a.no_verifier)
