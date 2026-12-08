#!/usr/bin/env python
"""Build the BIRD switch-gate label table from the scored actors and the gate features. No GPU.

One row per held-out question (439, from 67 databases that the actors also trained on). Labels come from the
two actors' rows (interlat/results_bird/<run>/rows.jsonl, written by eval_actor.py); features from
results/bird-4b-gate/features_val.csv (gate_features.py). Writes results/bird-4b-gate/label_table_val.csv.

  latent actor  bird-4b-latent-s1-2000-val, arm "latent": the sender's states in the message slot
  text actor    bird-4b-text-s1-1000-val,   arm "text":   the note as words in the message slot

The sender wrote 4 notes per question; each actor answered each note once, greedily (temperature 0). So the 4
repeats differ by the NOTE (the message), not by the actor's sampling: that is the difference from ALFWorld.

Columns
  qid, db_id                     the question and its database (the group to split on)
  prompt_tokens, question_words, hint_chars, n_tables, n_columns, h1_entropy
                                 what the sender knows before it writes (same for the 4 notes)
  latent_notes, text_notes       right (1) or wrong (0) for notes 0-3, e.g. "1011"
  latent_p, text_p               the share of the 4 notes answered correctly

Also prints what a gate could reach, by the honest measure: choose the channel per question on two notes, score
it on the other two (all 6 splits). Run from anywhere:  python scripts/bird/build_label_table.py
"""
import csv
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = {"latent": ("bird-4b-latent-s1-2000-val", "latent"), "text": ("bird-4b-text-s1-1000-val", "text")}
FEATURES = ROOT / "results/bird-4b-gate/features_val.csv"
OUT = ROOT / "results/bird-4b-gate/label_table_val.csv"
PRE_NOTE = ("db_id", "prompt_tokens", "question_words", "hint_chars", "n_tables", "n_columns", "h1_entropy")


def outcomes(run, arm):
    """qid -> [correct for note 0..3]"""
    out = {}
    for line in open(ROOT / "interlat/results_bird" / run / "rows.jsonl"):
        r = json.loads(line)
        if r["arm"] == arm:
            out.setdefault(r["qid"], {})[r["j"]] = int(r["correct"])
    assert all(sorted(v) == [0, 1, 2, 3] for v in out.values())
    return {q: [v[j] for j in range(4)] for q, v in out.items()}


def ceiling(L, T):
    """Choose per question on two notes, score on the other two; gain over always-text, in points."""
    gains = []
    for a in itertools.combinations(range(4), 2):
        b = [j for j in range(4) if j not in a]
        pick_latent = L[:, a].sum(1) > T[:, a].sum(1)                 # ties go to text, the better channel overall
        gains.append(np.where(pick_latent, L[:, b].mean(1), T[:, b].mean(1)).mean() - T[:, b].mean())
    return 100 * np.mean(gains)


def main():
    lat, txt = (outcomes(*RUNS[k]) for k in ("latent", "text"))
    first = {}
    for r in csv.DictReader(open(FEATURES)):
        first.setdefault(r["qid"], r)                                 # the question-level columns repeat on every note
    rows = []
    for qid in sorted(first, key=lambda q: int(q.split("-")[1])):
        row = {"qid": qid, **{c: first[qid][c] for c in PRE_NOTE}}
        for name, o in (("latent", lat), ("text", txt)):
            row[f"{name}_notes"] = "".join(map(str, o[qid]))
            row[f"{name}_p"] = sum(o[qid]) / 4
        rows.append(row)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    L = np.array([[int(c) for c in r["latent_notes"]] for r in rows])
    T = np.array([[int(c) for c in r["text_notes"]] for r in rows])
    n = len(rows)
    print(f"wrote {n} questions, {len({r['db_id'] for r in rows})} databases to {OUT}")
    print(f"always latent {100 * L.mean():.1f}%  always text {100 * T.mean():.1f}%  coin flip {50 * (L.mean() + T.mean()):.1f}%")
    print(f"questions where text is better on average {(T.mean(1) > L.mean(1)).sum()}, latent better {(L.mean(1) > T.mean(1)).sum()}, "
          f"equal {(L.mean(1) == T.mean(1)).sum()}")
    print(f"best channel per question, looking at the outcomes: {100 * np.maximum(L.mean(1), T.mean(1)).mean():.1f}% "
          f"(+{100 * (np.maximum(L.mean(1), T.mean(1)).mean() - T.mean()):.1f} over text; includes luck)")
    print(f"honest ceiling (choose on 2 notes, score on the other 2): {ceiling(L, T):+.1f} points over always-text")


if __name__ == "__main__":
    main()
