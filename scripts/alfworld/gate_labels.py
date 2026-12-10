#!/usr/bin/env python
"""The switch gate's answers on ALFWorld 4B, one row per game: which channel won, play by play.

Reads the label tables of oracle_gate.py (one greedy play per channel, unseen and seen) and, where they
exist, the sampled-seed rollouts of the two hidden-goal actors, and writes one table:

  game, set, message, type, room, goal
  latent_greedy, text_greedy      the single greedy play (0/1)
  n_plays                         sampled plays per channel (4 on unseen, 0 on seen today)
  latent_plays, text_plays        the sampled plays as a 0/1 string, one character per seed
  latent_p, text_p                win rate over the sampled plays; the greedy play when there are none

The gate joins its clues on message = qid (the game whose plan 0 was sent) and plan j = 0.
Run from interlat/, no GPU:
  python /work/ISAC/scripts/alfworld/gate_labels.py --out /work/ISAC/results/alfworld-4b-gate/answers.csv
"""
import argparse
import csv
import glob
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results_alfworld")
ap.add_argument("--latent_run", default="alfworld-4b-nogoal-latent-s1-500")
ap.add_argument("--text_run", default="alfworld-4b-nogoal-text-s1-500")
ap.add_argument("--tables", default="/work/ISAC/results/alfworld-4b-gate{}/label_table.csv",
                help="{} is replaced by '' for unseen and '-seen' for seen")
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
ap.add_argument("--tag", default="hidden_t03", help="sampled folders are <arm>-<tag>-s<seed>")
ap.add_argument("--out", required=True)
a = ap.parse_args()


def load(folder):
    out = {}
    for f in glob.glob(os.path.join(folder, "[0-9]*.json")):
        m = json.load(open(f))["meta"]
        out[m["error"].split("json_2.1.1/")[-1]] = int(bool(m["success"]))
    return out


rows = []
for split, suffix in (("unseen", ""), ("seen", "-seen")):
    lab = list(csv.DictReader(open(a.tables.format(suffix))))
    plays = {}
    for arm, run in (("latent", a.latent_run), ("text", a.text_run)):
        got = [load(os.path.join(a.results, run, split, f"{arm}-{a.tag}-s{s}")) for s in a.seeds]
        plays[arm] = [g for g in got if g]
        assert len(plays[arm]) in (0, len(a.seeds)), f"{split} {arm}: {len(plays[arm])} of {len(a.seeds)} seeds found"
    n = min(len(plays["latent"]), len(plays["text"]))
    for r in lab:
        row = {"game": r["game"], "set": split, "message": r["message"], "type": r["type"], "room": r["room"],
               "goal": r["goal"], "latent_greedy": int(r["latent"]), "text_greedy": int(r["text"]), "n_plays": n}
        for arm in ("latent", "text"):
            p = [g[r["game"]] for g in plays[arm]] if n else []
            row[f"{arm}_plays"] = "".join(map(str, p))
            row[f"{arm}_p"] = sum(p) / n if n else float(row[f"{arm}_greedy"])
        rows.append(row)
    lat = sum(r["latent_p"] for r in rows if r["set"] == split) / len(lab)
    txt = sum(r["text_p"] for r in rows if r["set"] == split) / len(lab)
    print(f"{split}: {len(lab)} games, {len({r['message'] for r in lab})} messages, {n} sampled plays per channel; "
          f"latent {100 * lat:.1f}%, text {100 * txt:.1f}%")
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} games -> {a.out}")
