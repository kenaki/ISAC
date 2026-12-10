#!/usr/bin/env python
"""Score the check gate (check_rule.py) from rollouts on disk: latent first, text when the latent actor's
first thought is flagged. No fitting, no GPU.

  seen, unseen   the games the rule was found on (post hoc). The numbers must stay: unseen 4 sampled plays
                 +3.0 over always latent, unseen greedy 79 -> 84 of 134, seen greedy 97 -> 100 of 140.
  blind          the 790 games of blind_games.csv, one greedy play per channel: the blind test. Gain = gate
                 minus the better single channel, 95% range by bootstrap over task folders, and an exact
                 two-sided sign test on the flagged games (text won and latent lost, against the reverse).

Run in the container from interlat/:
  python /work/ISAC/scripts/alfworld/gate_check.py                 # seen, unseen, and blind as far as played
Writes results/alfworld-4b-gate/gate_check.json, check_flags.csv (seen and unseen: the flag of every latent
play) and, for blind, answers_blind.csv (one row per game, with its flag).
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_rule  # noqa: E402

ISAC = os.path.abspath(os.path.join(HERE, "..", ".."))
GATE = os.path.join(ISAC, "results", "alfworld-4b-gate")


def plays(folder):
    """{game path below json_2.1.1: (won, conversations)} of one arm folder, its part folders included."""
    out = {}
    for root, _, files in os.walk(folder):
        for fn in files:
            if fn.endswith(".json") and fn[:-5].isdigit():
                d = json.load(open(os.path.join(root, fn)))
                out[d["meta"]["error"].split("json_2.1.1/")[-1]] = (int(bool(d["meta"]["success"])), d["conversations"])
    return out


def collection(run_dir, plan=0):
    qs = {}
    for l in open(os.path.join(run_dir, "questions.jsonl")):
        q = json.loads(l)
        qs[q["qid"]] = q
    notes = {}
    ndir = os.path.join(run_dir, "notes")
    for fn in sorted(os.listdir(ndir)):
        if fn.endswith(".jsonl"):
            for l in open(os.path.join(ndir, fn)):
                n = json.loads(l)
                if n["j"] == plan:
                    notes[n["qid"]] = n["text"]
    return qs, notes


def sign_test(w, l):
    """Exact two-sided p of w wins against l losses under a fair coin."""
    n = w + l
    if n == 0:
        return 1.0
    pmf = [math.comb(n, k) / 2 ** n for k in range(n + 1)]
    return min(1.0, sum(p for p in pmf if p <= pmf[w] * (1 + 1e-9)))


def score(L, T, F, groups, reps=4000):
    """Gate = text where flagged, else latent. Arrays are games x plays; groups = the resampling unit per game."""
    routed = np.where(F == 1, T, L)
    best = max(L.mean(), T.mean())
    rng = np.random.default_rng(0)
    names = np.unique(groups)
    rows = {g: np.flatnonzero(groups == g) for g in names}
    bs = []
    for _ in range(reps):
        i = np.concatenate([rows[g] for g in rng.choice(names, len(names))])
        bs.append(routed[i].mean() - max(L[i].mean(), T[i].mean()))
    fl = F == 1
    Tb = np.broadcast_to(T, L.shape)
    return {
        "games": int(L.shape[0]), "plays_per_game": int(L.shape[1]), "units": int(len(names)),
        "latent": round(100 * L.mean(), 2), "text": round(100 * T.mean(), 2), "gate": round(100 * routed.mean(), 2),
        "latent_wins": float(L.mean(1).sum()), "text_wins": float(T.mean(1).sum()), "gate_wins": float(routed.mean(1).sum()),
        "gain_over_better": round(100 * (routed.mean() - best), 2),
        "range95": [round(100 * np.percentile(bs, 2.5), 2), round(100 * np.percentile(bs, 97.5), 2)],
        "flagged_plays": int(fl.sum()), "flagged_games": int(fl.any(1).sum()),
        "flagged_latent_won": int(L[fl].sum()), "flagged_text_rate": round(100 * float(Tb[fl].mean()), 1) if fl.any() else None,
    }


def show(name, s):
    print(f"{name}: {s['games']} games x {s['plays_per_game']} play(s), {s['units']} resampling units | latent {s['latent']:.1f}, "
          f"text {s['text']:.1f}, gate {s['gate']:.1f} = {s['gain_over_better']:+.1f} [{s['range95'][0]:+.1f}, {s['range95'][1]:+.1f}] "
          f"over the better channel | flagged {s['flagged_plays']} plays in {s['flagged_games']} games: latent won "
          f"{s['flagged_latent_won']}, text rate there {s['flagged_text_rate']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_alfworld")
    ap.add_argument("--latent_run", default="alfworld-4b-nogoal-latent-s1-500")
    ap.add_argument("--text_run", default="alfworld-4b-nogoal-text-s1-500")
    ap.add_argument("--train_json", default="datasets/alfworld_dataset.json")
    ap.add_argument("--full", default="data/alfworld/collect/full")
    ap.add_argument("--blind", default="data/alfworld/collect/blind")
    ap.add_argument("--blind_msgs", default="data/alfworld/rollout/blind")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--out", default=os.path.join(GATE, "gate_check.json"))
    a = ap.parse_args()
    vocab = check_rule.vocabulary(a.train_json)
    print(f"actor wording: {len(vocab)} distinct words in the ETO games' replies", flush=True)
    out, flag_rows = {}, []

    # ---- the games the rule was found on ----
    ans = list(csv.DictReader(open(os.path.join(GATE, "answers.csv"))))
    qs, notes = collection(a.full)
    for split in ("unseen", "seen"):
        games = sorted(r["game"] for r in ans if r["set"] == split)
        row = {r["game"]: r for r in ans}
        msg = np.array([row[g]["message"] for g in games])
        sender = {m: check_rule.sender_text(qs[m]["prompt"], notes[m]) for m in set(msg)}
        base = os.path.join(a.results, "{}", split)
        settings = [("greedy", [("latent", "text")])]
        if int(row[games[0]]["n_plays"]):
            settings.append(("sampled", [(f"latent-hidden_t03-s{s}", f"text-hidden_t03-s{s}") for s in a.seeds]))
        for name, folders in settings:
            L, T, F = [], [], []
            for lat, txt in folders:
                pl, pt = plays(os.path.join(base.format(a.latent_run), lat)), plays(os.path.join(base.format(a.text_run), txt))
                L.append([pl[g][0] for g in games])
                T.append([pt[g][0] for g in games])
                F.append([int(check_rule.flagged(pl[g][1], vocab, sender[m])) for g, m in zip(games, msg)])
            L, T, F = (np.array(x, float).T for x in (L, T, F))
            for k, play in enumerate(["greedy"] if name == "greedy" else [f"s{s}" for s in a.seeds]):
                flag_rows += [{"game": g, "set": split, "play": play, "flag": int(F[i, k])} for i, g in enumerate(games)]
            if name == "sampled":   # a flagged play gets the text channel's win rate over the seeds
                T = T.mean(1, keepdims=True)
            out[f"{split}_{name}"] = score(L, T, F, msg)
            show(f"{split} {name}", out[f"{split}_{name}"])

    with open(os.path.join(GATE, "check_flags.csv"), "w", newline="") as f:   # read by gate_embed.py
        w = csv.DictWriter(f, fieldnames=["game", "set", "play", "flag"])
        w.writeheader()
        w.writerows(flag_rows)

    # ---- the blind test ----
    listed = list(csv.DictReader(open(os.path.join(GATE, "blind_games.csv"))))
    if os.path.exists(os.path.join(a.blind_msgs, "meta.json")):
        qs, notes = collection(a.blind)
        meta = json.load(open(os.path.join(a.blind_msgs, "meta.json")))["splits"]
        used = {}
        for c in meta.values():
            used.update(c["message_used"])
        pl, pt = {}, {}
        for c in sorted({r["chunk"] for r in listed}):
            pl.update(plays(os.path.join(a.results, a.latent_run, f"blind{c}", "latent")))
            pt.update(plays(os.path.join(a.results, a.text_run, f"blind{c}", "text")))
        rows = []
        for r in listed:
            game = f"isac_blind/blind{r['chunk']}/{r['game'].split('/', 1)[1]}/game.tw-pddl"
            if game in pl and game in pt:
                m = used.get(r["qid"], r["qid"])
                flag = check_rule.flagged(pl[game][1], vocab, check_rule.sender_text(qs[m]["prompt"], notes[m]))
                rows.append({**r, "message": m, "goal": qs[r["qid"]]["goal"], "latent_greedy": pl[game][0],
                             "text_greedy": pt[game][0], "flag": int(flag),
                             "unknown": " ".join(check_rule.unknown_words(check_rule.first_thought(pl[game][1]), vocab,
                                                                          check_rule.sender_text(qs[m]["prompt"], notes[m])))})
        print(f"blind: {len(rows)} of {len(listed)} games have both channels played"
              + ("" if len(rows) == len(listed) else "  (PARTIAL: not the test's result yet)"), flush=True)
        if rows:
            with open(os.path.join(GATE, "answers_blind.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            col = lambda k, sub: np.array([[x[k]] for x in sub], float)
            for name, sub in [("blind", rows)] + [(f"blind_{g}", [x for x in rows if x["group"] == g])
                                                  for g in ("validation", "left_out_train", "valid_train")]:
                if not sub:
                    continue
                s = score(col("latent_greedy", sub), col("text_greedy", sub), col("flag", sub),
                          np.array([x["task_folder"] for x in sub]))
                fl = [x for x in sub if x["flag"]]
                w = sum(x["text_greedy"] == 1 and x["latent_greedy"] == 0 for x in fl)
                l = sum(x["text_greedy"] == 0 and x["latent_greedy"] == 1 for x in fl)
                s.update({"complete": len(rows) == len(listed), "flagged_text_only": w, "flagged_latent_only": l,
                          "flagged_tied": len(fl) - w - l, "sign_test_p": round(sign_test(w, l), 4)})
                out[name] = s
                show(name, s)
                print(f"   flagged games: text only {w}, latent only {l}, tied {len(fl) - w - l}; sign test p = {s['sign_test_p']}", flush=True)
    else:
        print("blind: no messages exported yet", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
