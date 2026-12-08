#!/usr/bin/env python
"""Add the actor's prompt text (room description and goal) to the 0.5B ALFWorld label table. No GPU.

results/alfworld-0.5b-gate/label_table.csv (from gate_build_table.py) has the 4-play labels and the sender's
scalar features but no text. The room and goal text is in the first turn of every rollout file in
interlat/logs/alfworld-0.5b/gate_labels_t03/, joined here by game path.

Writes results/alfworld-0.5b-gate/label_table_text.csv: the same rows and columns plus
  room_text   what the actor sees about the room
  goal        the task sentence (visible to the 0.5B actor; the 4B runs hide it)
The sender's plan text is not in the rollouts (it lives in the Spark's data/ folder), so it is not added.

Run from anywhere:  python scripts/alfworld-0.5b/add_prompt_text.py
"""
import csv
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROLLOUTS = ROOT / "interlat/logs/alfworld-0.5b/gate_labels_t03"
TABLE = ROOT / "results/alfworld-0.5b-gate/label_table.csv"
OUT = ROOT / "results/alfworld-0.5b-gate/label_table_text.csv"


def prompt_text():
    """game path -> (room_text, goal), from the first turn of the latent actor's seed-1 rollouts."""
    texts = {}
    for f in glob.glob(str(ROLLOUTS / "latent/seed1-*/[0-9]*.json")):
        j = json.load(open(f))
        room, goal = j["conversations"][0]["value"].rsplit("You are in the middle of a room.", 1)[1].split("\nYour task is to: ")
        texts[j["meta"]["error"].split("json_2.1.1/")[-1]] = ("You are in the middle of a room." + room, goal.strip())
    return texts


def main():
    texts = prompt_text()
    rows = list(csv.DictReader(open(TABLE)))
    for r in rows:
        r["room_text"], r["goal"] = texts[r["game"]]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} games to {OUT}")


if __name__ == "__main__":
    main()
