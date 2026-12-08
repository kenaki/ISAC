#!/usr/bin/env python
"""Turn the sampled ALFWorld 4B rollout traces into one label table (no GPU, no rollouts).

Reads the T 0.3, seeds 1-4 traces of the latent and the text actor on the 134 unseen games
(interlat/results_alfworld/alfworld-4b-nogoal-{latent,text}-s1-500/unseen/<arm>-hidden_t03-s<k>/trace.txt) and
joins them to the greedy label table (task type, room, message id, goal sentence).

One row per game:
  latent_plays, text_plays   win/loss of seeds 1-4, e.g. "1011" = won with seeds 1, 3, 4
  latent_p, text_p           the share of the 4 plays won
  room_text                  what the actor sees about the room (the goal is hidden from it)
  plan                       the sender's plan for this game (the text message)

Run from anywhere:  python scripts/alfworld/traces_to_labels.py
"""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "interlat/results_alfworld"
GREEDY = ROOT / "results/alfworld-4b-gate/label_table.csv"
OUT = ROOT / "results/alfworld-4b-gate-sampled/label_table.csv"
SEEDS = (1, 2, 3, 4)


def read_trace(path):
    """game -> (won, room_text, plan) for every game block of one trace file."""
    games = {}
    for block in path.read_text().split("################ GAME ")[1:]:
        game = block.split(" | variant")[0].split("json_2.1.1/")[-1]
        won = "RESULT: success=True" in block
        plan = block.split("SENDER PLAN (used as the message only in text mode):\n", 1)[1]
        plan = plan.split("\n\n=============== agent call")[0].strip()
        room = re.search(r"^You are in the middle of a room\..*$", block, re.M).group(0)
        games[game] = (won, room, plan)
    return games


def read_arm(arm):
    run = RUNS / f"alfworld-4b-nogoal-{arm}-s1-500" / "unseen"
    return [read_trace(run / f"{arm}-hidden_t03-s{s}" / "trace.txt") for s in SEEDS]


def main():
    greedy = {r["game"]: r for r in csv.DictReader(open(GREEDY))}
    latent, text = read_arm("latent"), read_arm("text")
    rows = []
    for game, g in sorted(greedy.items()):
        row = {k: g[k] for k in ("game", "type", "room", "message", "goal", "plan_tokens")}
        _, row["room_text"], row["plan"] = latent[0][game]
        for name, runs in (("latent", latent), ("text", text)):
            wins = [int(run[game][0]) for run in runs]
            row[f"{name}_plays"] = "".join(map(str, wins))
            row[f"{name}_p"] = sum(wins) / len(wins)
        rows.append(row)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    print(f"wrote {n} games to {OUT}")
    print(f"latent {100 * sum(r['latent_p'] for r in rows) / n:.1f}%  text {100 * sum(r['text_p'] for r in rows) / n:.1f}%")


if __name__ == "__main__":
    main()
