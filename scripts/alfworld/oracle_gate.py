#!/usr/bin/env python
"""What an oracle switch gate could reach on the ALFWorld rollouts, and how much of it a gate could see.

Reads the rollout folders of one latent actor and one text actor (scripts/alfworld/rollout.sh), joins the
games by game file, and writes a label table and the numbers below.

  game oracle      per game, the channel that won (the usual "oracle gate"). An upper bound that also
                   counts luck: it looks at the outcome it is supposed to predict.
  message oracle   per sender message, the channel that won more of that message's games. A gate decides
                   before the game from the sender's side, and games that share a task text share a
                   message, so no gate of that kind can beat this.
  held-out choice  for messages with several games: pick the channel on one game, score it on another game
                   with the same message. This is what the message oracle keeps once it has to repeat.
  task-type gate   pick the channel by the game's task type, chosen on the other messages (leave one
                   message out). The simplest real gate.

Run from interlat/ (no GPU):
  python /work/ISAC/scripts/alfworld/oracle_gate.py --latent results_alfworld/<latent run>-<step>/unseen/latent \
      --text results_alfworld/<text run>-<step>/unseen/text --out ../results/alfworld-4b-gate
"""
import argparse
import collections
import csv
import glob
import json
import os
import random
import re
from math import comb


def load(folder):
    games = {}
    for f in glob.glob(os.path.join(folder, "**", "[0-9]*.json"), recursive=True):
        m = json.load(open(f))["meta"]
        games[m["error"].split("json_2.1.1/")[-1]] = m
    return games


def plans_from_trace(folder):
    """game file -> the sender plan the harness looked up for it (printed at the top of every game)."""
    out = {}
    for f in glob.glob(os.path.join(folder, "**", "trace.txt"), recursive=True):
        for block in open(f).read().split("################ GAME ")[1:]:
            game = block.split(" | variant")[0].split("json_2.1.1/")[-1]
            plan = block.split("SENDER PLAN (used as the message only in text mode):\n", 1)[1]
            out[game] = plan.split("\n\n=============== agent call")[0].strip()
    return out


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--run_dir", default="data/alfworld/collect/full")
    ap.add_argument("--set", default="unseen")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=5000)
    a = ap.parse_args()
    L, T = load(a.latent), load(a.text)
    assert set(L) == set(T) and L, (len(L), len(T))
    plans = plans_from_trace(a.latent)

    qs = {}
    for l in open(os.path.join(a.run_dir, "questions.jsonl")):
        q = json.loads(l)
        if q["split"] == a.set:
            qs[q["qid"]] = q
    by_plan = {}
    for fn in sorted(glob.glob(os.path.join(a.run_dir, "notes", "*.jsonl"))):
        for l in open(fn):
            n = json.loads(l)
            if n["j"] == 0 and n["qid"] in qs:
                by_plan[n["text"].strip()] = (n["qid"], n["n_tokens"])

    rows = []
    for g in sorted(L):
        qid, n_tok = by_plan[plans[g]]
        m = re.match(r"valid_\w+/([a-z_]+)-.*-(\d+)/", g)
        rows.append({"game": g, "type": m.group(1), "room": m.group(2), "message": qid, "goal": qs[qid]["goal"],
                     "plan_tokens": n_tok, "latent": int(L[g]["success"]), "text": int(T[g]["success"]),
                     "latent_steps": L[g]["steps"], "text_steps": T[g]["steps"]})
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "label_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    pct = lambda k, d=n: round(100 * k / d, 1)
    lat, txt = sum(r["latent"] for r in rows), sum(r["text"] for r in rows)
    best_arm = "latent" if lat >= txt else "text"
    best = max(lat, txt)
    both = sum(r["latent"] and r["text"] for r in rows)
    lo = sum(r["latent"] and not r["text"] for r in rows)
    to = sum(r["text"] and not r["latent"] for r in rows)
    res = {"games": n, "latent": lat, "text": txt, "both": both, "latent_only": lo, "text_only": to,
           "neither": n - both - lo - to, "mcnemar_p": round(mcnemar(lo, to), 3)}
    print(f"games {n} | latent {lat} ({pct(lat)}%) | text {txt} ({pct(txt)}%) | coin flip {pct((lat + txt) / 2)}%")
    print(f"both {both}, latent only {lo}, text only {to}, neither {n - both - lo - to}; McNemar p {res['mcnemar_p']}")

    # ---- game oracle ----
    game_or = both + lo + to
    print(f"game oracle      {game_or} ({pct(game_or)}%) = +{pct(game_or - best)} over {best_arm}")

    # ---- message oracle: one choice per sender message ----
    msgs = collections.defaultdict(list)
    for r in rows:
        msgs[r["message"]].append(r)
    msg_or = sum(max(sum(r["latent"] for r in rs), sum(r["text"] for r in rs)) for rs in msgs.values())
    sizes = collections.Counter(len(rs) for rs in msgs.values())
    print(f"message oracle   {msg_or} ({pct(msg_or)}%) = +{pct(msg_or - best)} over {best_arm}   "
          f"({len(msgs)} messages; games per message {dict(sorted(sizes.items()))})")

    # bootstrap over messages (games of one message stay together)
    random.seed(0)
    keys = list(msgs)
    g_gain, m_gain, d_arm = [], [], []
    for _ in range(a.boot):
        samp = [msgs[random.choice(keys)] for _ in keys]
        flat = [r for rs in samp for r in rs]
        la, te = sum(r["latent"] for r in flat), sum(r["text"] for r in flat)
        go = sum(r["latent"] or r["text"] for r in flat)
        mo = sum(max(sum(r["latent"] for r in rs), sum(r["text"] for r in rs)) for rs in samp)
        g_gain.append(100 * (go - max(la, te)) / len(flat))
        m_gain.append(100 * (mo - max(la, te)) / len(flat))
        d_arm.append(100 * (la - te) / len(flat))
    ci = lambda v: [round(sorted(v)[int(0.025 * len(v))], 1), round(sorted(v)[int(0.975 * len(v))], 1)]
    print(f"  95% ranges over messages: latent - text {ci(d_arm)} pts, game oracle gain {ci(g_gain)}, "
          f"message oracle gain {ci(m_gain)}")

    # ---- do the outcomes repeat inside a message? ----
    multi = {k: rs for k, rs in msgs.items() if len(rs) > 1}
    pairs = [(x, y) for rs in multi.values() for i, x in enumerate(rs) for j, y in enumerate(rs) if i != j]
    agree = lambda key: pct(sum(x[key] == y[key] for x, y in pairs), len(pairs))
    exp = lambda p: round(100 * (p * p + (1 - p) * (1 - p)), 1)   # two unrelated games at that win rate
    pl = sum(r["latent"] for rs in multi.values() for r in rs) / sum(len(rs) for rs in multi.values())
    pt = sum(r["text"] for rs in multi.values() for r in rs) / sum(len(rs) for rs in multi.values())
    print(f"same message, another game ({len(multi)} messages, {sum(len(rs) for rs in multi.values())} games, "
          f"{len(pairs)} ordered pairs): latent gives the same result in {agree('latent')}% "
          f"(unrelated games: {exp(pl)}%), text in {agree('text')}% ({exp(pt)}%)")
    # choose the channel on game x, score on game y of the same message
    default = best_arm
    pick = lambda x: "latent" if x["latent"] > x["text"] else "text" if x["text"] > x["latent"] else default
    held = sum(y[pick(x)] for x, y in pairs)
    base_l, base_t = sum(y["latent"] for _, y in pairs), sum(y["text"] for _, y in pairs)
    orac = sum(y["latent"] or y["text"] for _, y in pairs)
    disc = [(x, y) for x, y in pairs if x["latent"] != x["text"]]
    same_winner = sum((y["latent"] != y["text"]) and (y["latent"] > y["text"]) == (x["latent"] > x["text"]) for x, y in disc)
    opp_winner = sum((y["latent"] != y["text"]) and (y["latent"] > y["text"]) != (x["latent"] > x["text"]) for x, y in disc)
    print(f"held-out choice  {pct(held, len(pairs))}%  against latent {pct(base_l, len(pairs))}%, text "
          f"{pct(base_t, len(pairs))}%, game oracle {pct(orac, len(pairs))}% on the same pairs")
    print(f"  when one channel won game x alone ({len(disc)} pairs): on game y the same channel won alone in "
          f"{same_winner}, the other channel alone in {opp_winner}, both or neither in {len(disc) - same_winner - opp_winner}")

    # does a message's channel preference (latent win - text win) repeat across its games? Shuffle test.
    d_of = [[r["latent"] - r["text"] for r in rs] for rs in multi.values()]
    stat = lambda groups: sum(x * y for g in groups for i, x in enumerate(g) for y in g[i + 1:])
    obs, flat_d, hits = stat(d_of), [x for g in d_of for x in g], 0
    for _ in range(20000):
        random.shuffle(flat_d)
        it = iter(flat_d)
        hits += stat([[next(it) for _ in g] for g in d_of]) >= obs
    res["preference_repeat_p"] = round((hits + 1) / 20001, 4)
    print(f"  shuffle test of 'a message's preferred channel repeats on its other games': p = {res['preference_repeat_p']}")

    # ---- where each channel wins alone ----
    for name, key in (("room", "room"),):
        print(f"by {name}: " + "; ".join(
            f"{v}: n={sum(r[key] == v for r in rows)}, latent only {sum(r[key] == v and r['latent'] > r['text'] for r in rows)}, "
            f"text only {sum(r[key] == v and r['text'] > r['latent'] for r in rows)}" for v in sorted({r[key] for r in rows})))
    grp = {"latent only": [r for r in rows if r["latent"] > r["text"]], "text only": [r for r in rows if r["text"] > r["latent"]],
           "both": [r for r in rows if r["latent"] and r["text"]], "neither": [r for r in rows if not r["latent"] and not r["text"]]}
    print("plan length (tokens, mean): " + ", ".join(f"{k} {sum(r['plan_tokens'] for r in v) / len(v):.0f}" for k, v in grp.items()))

    # ---- task-type gate, leave one message out ----
    types = sorted({r["type"] for r in rows})
    print("by task type:")
    for t in types:
        rs = [r for r in rows if r["type"] == t]
        print(f"  {t:32s} n={len(rs):3d}  latent {sum(r['latent'] for r in rs):3d}  text {sum(r['text'] for r in rs):3d}  "
              f"either {sum(r['latent'] or r['text'] for r in rs):3d}")
    in_sample = sum(max(sum(r["latent"] for r in rows if r["type"] == t), sum(r["text"] for r in rows if r["type"] == t))
                    for t in types)
    loo = 0
    for k, rs in msgs.items():
        rest = [r for r in rows if r["message"] != k]
        for r in rs:
            same = [x for x in rest if x["type"] == r["type"]]
            la, te = sum(x["latent"] for x in same), sum(x["text"] for x in same)
            loo += r["latent" if la > te else "text" if te > la else best_arm]
    print(f"task-type gate   chosen on all games {in_sample} ({pct(in_sample)}%); chosen on the other messages "
          f"{loo} ({pct(loo)}%) = {pct(loo - best):+} over {best_arm}")

    # ---- steps ----
    bw = [r for r in rows if r["latent"] and r["text"]]
    print(f"steps when both win ({len(bw)} games): latent {sum(r['latent_steps'] for r in bw) / len(bw):.1f}, "
          f"text {sum(r['text_steps'] for r in bw) / len(bw):.1f}, the faster one "
          f"{sum(min(r['latent_steps'], r['text_steps']) for r in bw) / len(bw):.1f}")

    res.update({"game_oracle": game_or, "message_oracle": msg_or, "messages": len(msgs),
                "ci_latent_minus_text": ci(d_arm), "ci_game_oracle_gain": ci(g_gain), "ci_message_oracle_gain": ci(m_gain),
                "held_out_choice_pct": pct(held, len(pairs)), "held_out_latent_pct": pct(base_l, len(pairs)),
                "held_out_text_pct": pct(base_t, len(pairs)), "pairs": len(pairs),
                "type_gate_in_sample": in_sample, "type_gate_leave_message_out": loo})
    json.dump(res, open(os.path.join(a.out, "oracle.json"), "w"), indent=1)
    print(f"wrote {a.out}/label_table.csv and oracle.json")


if __name__ == "__main__":
    main()
