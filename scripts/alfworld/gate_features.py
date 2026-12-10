#!/usr/bin/env python
"""The switch gate's inputs on ALFWorld (the clue table), one row per game x plan, from a finished collection.

Everything here is known at the sender before anything is sent: the room and goal text, the plan, and the
sender's states and entropies over the plan. Nothing uses a rollout, an expert trajectory or the game file.
Nothing is standardised or fitted here; that happens inside the gate's folds (gate_train.py).

Run in the container from interlat/ (safetensors is there; no GPU):
  python /work/ISAC/scripts/alfworld/gate_features.py --run_dir data/alfworld/collect/full \
      --out_csv /work/ISAC/results/alfworld-4b-gate/features.csv --out_npz data/alfworld/gate/features.npz

Scalar clues (CSV)
  the task        type (from the goal's wording, one of the 12 goal templates), goal_object, goal_target
  the room        n_receptacles, n_recep_types, room_types (type:count list)
  the sender      prompt_tokens, h1_entropy (uncertainty about its first word)
  the plan        note_tokens, ent_mean, ent_max, ent_std, ent_first8, ent_frac_gt1, state_norm, attempts
  plan content    quotes_goal       the goal sentence appears word for word
                  obj_mentions      times the goal object is named
                  names_target      the goal's receptacle (or lamp) is named
                  names_appliance   the appliance the task type needs is named (fridge / microwave / sink /
                                    lamp); 1 when the type needs none
                  other_appliances  other appliances named (fridge, microwave, sink, stove, toaster, coffee machine)
                  plan_steps        numbered steps
                  room_types_share  share of the room's receptacle types the plan names
                  recep_not_in_room receptacle types the plan names that the room does not have
  across the game's plans (same value on each of its rows)
                  plans_len_cv, plans_appliance_share, plans_recep_jaccard, plans_cos
Vector clues (NPZ, float16): h1_layers [Q, 37, H], note_mean [N, H], note_last [N, H], with qids and note_ids.

With --labels the script also checks the text-derived task type, object and target against the game paths
in the label tables (the path is used for this check only).
"""
import argparse
import csv
import itertools
import json
import os
import re
from collections import defaultdict

import numpy as np
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--run_dir", default="data/alfworld/collect/full")
ap.add_argument("--splits", nargs="+", default=["seen", "unseen"], help="add train for all 3,393 games (reads 76 GB)")
ap.add_argument("--out_csv", required=True)
ap.add_argument("--out_npz", required=True)
ap.add_argument("--labels", nargs="*", default=["/work/ISAC/results/alfworld-4b-gate/label_table.csv",
                                                "/work/ISAC/results/alfworld-4b-gate-seen/label_table.csv"])
a = ap.parse_args()

# ---------------------------------------------------------------- text clues
GOALS = [  # (regex on the goal sentence, task type)
    (r"(?:look at (?P<o>\w+) under the (?P<t>\w+)|examine the (?P<o2>\w+) with the (?P<t2>\w+))", "look_at_obj_in_light"),
    (r"(?:put two (?P<o>\w+) in (?P<t>\w+)|find two (?P<o2>\w+) and put them in (?P<t2>\w+))", "pick_two_obj_and_place"),
    (r"(?:cool some (?P<o>\w+) and put it in (?P<t>\w+)|put a cool (?P<o2>\w+) in (?P<t2>\w+))", "pick_cool_then_place_in_recep"),
    (r"(?:heat some (?P<o>\w+) and put it in (?P<t>\w+)|put a hot (?P<o2>\w+) in (?P<t2>\w+))", "pick_heat_then_place_in_recep"),
    (r"(?:clean some (?P<o>\w+) and put it in (?P<t>\w+)|put a clean (?P<o2>\w+) in (?P<t2>\w+))", "pick_clean_then_place_in_recep"),
    (r"(?:put some (?P<o>\w+) on (?P<t>\w+)|put an? (?P<o2>\w+) in (?P<t2>\w+))", "pick_and_place_simple"),
]
GOALS = [(re.compile("^" + p + r"\.?$"), t) for p, t in GOALS]


def parse_goal(goal):
    g = goal.strip().lower()
    for p, t in GOALS:
        m = p.match(g)
        if m:
            d = m.groupdict()
            return t, d["o"] or d["o2"], d["t"] or d["t2"]
    raise ValueError(f"goal matches no template: {goal!r}")


# receptacle types as the room text writes them -> how a plan may write them
RECEP = {
    "armchair": r"arm[\s-]*chairs?", "bathtubbasin": r"bath[\s-]*tub(?:[\s-]*basin)?s?", "bed": r"beds?",
    "cabinet": r"cabinets?", "cart": r"carts?", "coffeemachine": r"coffee[\s-]*(?:machine|maker)s?",
    "coffeetable": r"coffee[\s-]*tables?", "countertop": r"counter(?:[\s-]*top)?s?", "desk": r"desks?(?![\s-]*lamp)",
    "diningtable": r"dining[\s-]*tables?", "drawer": r"drawers?", "dresser": r"dressers?",
    "fridge": r"(?:fridge|refrigerator)s?", "garbagecan": r"(?:garbage|trash)(?:[\s-]*(?:can|bin))?s?",
    "handtowelholder": r"hand[\s-]*towel[\s-]*holders?", "laundryhamper": r"(?:laundry[\s-]*)?hampers?",
    "microwave": r"microwaves?", "ottoman": r"ottomans?", "safe": r"safes?(?=\s*(?:\d|\(|\*|,|\.|$))|\bthe safe",
    "shelf": r"(?:shelf|shelves)", "sidetable": r"side[\s-]*tables?", "sinkbasin": r"sinks?(?:[\s-]*basins?)?",
    "sofa": r"(?:sofa|couch)s?", "stoveburner": r"stove(?:[\s-]*burner)?s?", "toaster": r"toasters?",
    "toilet": r"toilets?(?![\s-]*paper)", "toiletpaperhanger": r"toilet[\s-]*paper[\s-]*(?:hanger|holder)s?",
    "towelholder": r"(?<!hand)(?<!hand )(?<!hand-)towel[\s-]*holders?", "tvstand": r"tv[\s-]*stands?",
}
RECEP = {k: re.compile(r"(?<![a-z])(?:" + v + r")(?![a-z])") for k, v in RECEP.items()}
LAMP = re.compile(r"(?<![a-z])(?:desk|floor)?[\s-]*lamps?(?![a-z])")
APPLIANCE = {"pick_cool_then_place_in_recep": "fridge", "pick_heat_then_place_in_recep": "microwave",
             "pick_clean_then_place_in_recep": "sinkbasin", "look_at_obj_in_light": "lamp"}
APPLIANCES = ("fridge", "microwave", "sinkbasin", "stoveburner", "toaster", "coffeemachine")
STEP = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?\s*(?:step\s*)?\d+[.:)]", re.I | re.M)
ROOM_ITEM = re.compile(r"an?\s+([a-z]+)\s+\d+$")


def room_types(room):
    m = re.search(r"you see (.*)\.$", room.strip())
    out = defaultdict(int)
    for it in re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(1)):
        out[ROOM_ITEM.match(it.strip()).group(1)] += 1
    return dict(out)


def mentions(low):
    return {k for k, p in RECEP.items() if p.search(low)}


def plan_clues(text, goal, ttype, obj, target, rtypes):
    low = text.lower()
    said = mentions(low)
    obj_pat = re.compile(r"(?<![a-z])" + re.escape(obj) + r"(?:s|es)?(?![a-z])")
    n_obj = len(obj_pat.findall(low))
    if len(obj) >= 8:  # compound names (alarmclock, soapbottle) are often written with a space
        n_obj = max(n_obj, re.sub(r"[\s-]+", "", low).count(obj))
    tgt = bool(LAMP.search(low)) if "lamp" in target else target in said
    need = APPLIANCE.get(ttype)
    has = 1 if need is None else int(bool(LAMP.search(low)) if need == "lamp" else need in said)
    return {
        "quotes_goal": int(goal.strip().lower().rstrip(".") in low),
        "obj_mentions": n_obj,
        "names_target": int(tgt),
        "names_appliance": has,
        "other_appliances": sum(1 for x in APPLIANCES if x in said and x != need),
        "plan_steps": len(STEP.findall(text)),
        "room_types_share": round(len(said & set(rtypes)) / len(rtypes), 4),
        "recep_not_in_room": len(said - set(rtypes)),
    }, said & set(rtypes)


# ---------------------------------------------------------------- inputs
qs = [json.loads(l) for l in open(os.path.join(a.run_dir, "questions.jsonl"))]
qs = [q for q in qs if q["split"] in a.splits]
want = {q["qid"] for q in qs}
notes = defaultdict(dict)
ndir = os.path.join(a.run_dir, "notes")
for fn in sorted(os.listdir(ndir)):
    if fn.endswith(".jsonl"):
        for l in open(os.path.join(ndir, fn)):
            n = json.loads(l)
            if n["qid"] in want:
                notes[n["qid"]][n["j"]] = n
sdir = os.path.join(a.run_dir, "states")
q_at, n_at = {}, {}
for fn in sorted(os.listdir(sdir)):
    if fn.endswith(".json"):
        idx = json.load(open(os.path.join(sdir, fn)))
        shard = os.path.join(sdir, fn[:-5] + ".safetensors")
        for pos, qid in enumerate(idx["questions"]):
            q_at[qid] = (shard, pos)
        for e in idx["notes"]:
            n_at[e["id"]] = (e["start"], e["len"])

by_shard = defaultdict(list)
for q in qs:
    by_shard[q_at[q["qid"]][0]].append(q)
rows, qids, note_ids, h1s, means, lasts = [], [], [], [], [], []
for shard in sorted(by_shard):
    with safe_open(shard, "np") as f:
        h1_layers, h1_ent = f.get_slice("h1_layers"), f.get_tensor("h1_entropy")
        states, ent = f.get_slice("note_states"), f.get_tensor("note_entropy")
        for q in by_shard[shard]:
            pos = q_at[q["qid"]][1]
            ttype, obj, target = parse_goal(q["goal"])
            rt = room_types(q["room"])
            qids.append(q["qid"])
            h1s.append(h1_layers[pos:pos + 1][0].astype(np.float16))
            pre = {"qid": q["qid"], "split": q["split"], "goal": q["goal"], "type": ttype, "goal_object": obj,
                   "goal_target": target, "n_receptacles": sum(rt.values()), "n_recep_types": len(rt),
                   "room_types": ";".join(f"{k}:{v}" for k, v in sorted(rt.items())),
                   "prompt_tokens": q["prompt_tokens"], "h1_entropy": round(float(h1_ent[pos]), 5)}
            game_rows, game_means, game_sets = [], [], []
            for j in sorted(notes[q["qid"]]):
                n = notes[q["qid"]][j]
                start, length = n_at[n["id"]]
                assert length == n["n_tokens"], (n["id"], length, n["n_tokens"])
                e = ent[start:start + length]
                s = states[start:start + length].astype(np.float32)
                clues, said = plan_clues(n["text"], q["goal"], ttype, obj, target, rt)
                note_ids.append(n["id"])
                means.append(s.mean(0).astype(np.float16))
                lasts.append(s[-1].astype(np.float16))
                game_means.append(s.mean(0))
                game_sets.append(said)
                game_rows.append({**pre, "j": j, "note_id": n["id"], "note_tokens": length,
                                  "ent_mean": round(float(e.mean()), 5), "ent_max": round(float(e.max()), 5),
                                  "ent_std": round(float(e.std()), 5), "ent_first8": round(float(e[:8].mean()), 5),
                                  "ent_frac_gt1": round(float((e > 1.0).mean()), 5),
                                  "state_norm": round(float(np.linalg.norm(s, axis=1).mean()), 3),
                                  "attempts": n["attempts"], **clues})
            # across the game's plans
            lens = np.array([r["note_tokens"] for r in game_rows], float)
            pairs = list(itertools.combinations(range(len(game_rows)), 2))
            cos = [float(game_means[i] @ game_means[k] / (np.linalg.norm(game_means[i]) * np.linalg.norm(game_means[k])))
                   for i, k in pairs]
            jac = [len(game_sets[i] & game_sets[k]) / max(1, len(game_sets[i] | game_sets[k])) for i, k in pairs]
            agg = {"plans_len_cv": round(float(lens.std() / lens.mean()), 4),
                   "plans_appliance_share": round(float(np.mean([r["names_appliance"] for r in game_rows])), 3),
                   "plans_recep_jaccard": round(float(np.mean(jac)), 4) if jac else 1.0,
                   "plans_cos": round(float(np.mean(cos)), 5) if cos else 1.0}
            rows += [{**r, **agg} for r in game_rows]
    print(f"[gate features] {os.path.basename(shard)}: {len(by_shard[shard])} games", flush=True)

os.makedirs(os.path.dirname(os.path.abspath(a.out_csv)), exist_ok=True)
os.makedirs(os.path.dirname(os.path.abspath(a.out_npz)), exist_ok=True)
with open(a.out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
np.savez(a.out_npz, qids=np.array(qids), note_ids=np.array(note_ids), h1_layers=np.stack(h1s),
         note_mean=np.stack(means), note_last=np.stack(lasts))
print(f"[gate features] {len(qids)} games, {len(rows)} plans -> {a.out_csv} ({len(rows[0])} columns), {a.out_npz}")

# ---------------------------------------------------------------- checks
num = [k for k, v in rows[0].items() if isinstance(v, (int, float))]
bad = [(r["note_id"], k) for r in rows for k in num if not np.isfinite(r[k])]
print(f"check: non-finite values {len(bad)}; plans per game {sorted({len(notes[q]) for q in qids})}")
by_qid = {r["qid"]: r for r in rows if r["j"] == 0}
for path in a.labels:
    if not os.path.exists(path):
        print(f"check: {path} not found, skipped")
        continue
    lab = list(csv.DictReader(open(path)))
    miss = [r["message"] for r in lab if r["message"] not in by_qid]
    t_bad = o_bad = g_bad = n_bad = 0
    for r in lab:
        if r["message"] not in by_qid:
            continue
        f_ = by_qid[r["message"]]
        parts = r["game"].split("/")[1].split("-")  # type-Object-Movable-Parent-scene
        t_bad += f_["type"] != r["type"]
        o_bad += f_["goal_object"] != parts[1].lower()
        g_bad += f_["goal_target"] != parts[3].lower()
        n_bad += int(f_["note_tokens"]) != int(r["plan_tokens"])
    print(f"check: {path}: {len(lab)} games, {len({r['message'] for r in lab})} messages; message not found {len(miss)}; "
          f"type differs from the path {t_bad}; object differs {o_bad}; target differs {g_bad}; plan length differs {n_bad}")
