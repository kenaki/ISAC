#!/usr/bin/env python
"""Count the games won in the rollout folders written by scripts/alfworld/rollout.sh.

  python /work/ISAC/scripts/alfworld/rollout_summary.py results_alfworld/<run>-<step>          every set and arm
  python /work/ISAC/scripts/alfworld/rollout_summary.py results_alfworld/<run>-<step>/unseen/latent

One line per <set>/<arm>: games played, games won, how the others ended (20 steps used up, or an agent
error, which is a crash and not a result), mean steps of the won games, and seconds per game. A folder with
fewer games than its set is marked partial. Writes summary.json next to what it read.
"""
import csv
import json
import os
import sys

SET_SIZE = {"seen": 140, "unseen": 134}
_BLIND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "alfworld-4b-gate", "blind_games.csv")
if os.path.exists(_BLIND):  # the chunks of the 790 games (blind_games.py)
    for _r in csv.DictReader(open(_BLIND)):
        SET_SIZE["blind" + _r["chunk"]] = SET_SIZE.get("blind" + _r["chunk"], 0) + 1


def read(folder):
    """All games under one arm folder (its part folders included), keyed by game file."""
    games, secs = {}, []
    for root, _, files in os.walk(folder):
        for fn in files:
            if fn.endswith(".json") and fn[:-5].isdigit():
                g = json.load(open(os.path.join(root, fn)))["meta"]
                games[g["error"]] = g  # meta.error holds the game file
        if "performance_metrics.csv" in files:
            secs += [float(r["wall_time_ms_total"]) / 1000 for r in csv.DictReader(open(os.path.join(root, "performance_metrics.csv")))]
    return games, secs


def main():
    top = sys.argv[1].rstrip("/")
    arms = []
    for root, dirs, files in os.walk(top):
        if "run_config.txt" in files:
            arm = root
            if os.path.basename(arm).startswith("part"):
                arm = os.path.dirname(arm)
            if arm not in arms:
                arms.append(arm)
    out = {}
    for arm in sorted(arms):
        games, secs = read(arm)
        if not games:
            continue
        name = os.path.relpath(arm, top) if arm != top else os.path.basename(arm)
        won = [g for g in games.values() if g["success"]]
        reasons = {}
        for g in games.values():
            reasons[g["terminate_reason"]] = reasons.get(g["terminate_reason"], 0) + 1
        size = next((n for s, n in SET_SIZE.items() if f"/{s}/" in arm + "/"), None)
        out[name] = {
            "games": len(games), "won": len(won), "success_pct": round(100 * len(won) / len(games), 1),
            "ended": reasons, "mean_steps_won": round(sum(g["steps"] for g in won) / len(won), 1) if won else None,
            "sec_per_game": round(sum(secs) / len(secs), 1) if secs else None,
            "partial": bool(size and len(games) < size),
        }
        s = out[name]
        print(f"{name:40s} {s['won']:3d}/{s['games']:3d} won = {s['success_pct']:5.1f}%"
              f"{'  (partial)' if s['partial'] else ''}  ended {s['ended']}  steps when won {s['mean_steps_won']}"
              f"  {s['sec_per_game']} s/game")
        if reasons.get("agent error"):
            print(f"  !! {reasons['agent error']} games ended in an agent error: a crash, not a result (see log.txt)")
    json.dump(out, open(os.path.join(top, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
