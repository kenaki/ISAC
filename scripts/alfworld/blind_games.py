#!/usr/bin/env python
"""The 790 ALFWorld games that no actor trained on and nobody has played: the frozen list, the folders the
rollout plays them from, and the task text of each.

Groups:
  validation      155  ETO games the trainer held out for the validation loss (core_training/data_processor.py:
                       a shuffle of the training file with seed 42, the first 5%)
  left_out_train  435  games in ALFWorld's train folder that are not in the ETO file
  valid_train     200  ALFWorld's valid_train folder, which nothing else uses

The rollout loads every message of a set into memory, so the 790 games are cut into 3 chunks (blind0..2),
each its own set. Games of one task folder (type, object, receptacle, room) stay in one chunk: games with the
same task text play with the same message, and those only occur inside a folder.

Stage 1, no GPU, host or container, from the ISAC root:
  python3 scripts/alfworld/blind_games.py list
    results/alfworld-4b-gate/blind_games.csv   qid, group, chunk, game, task_folder, type, eto_id. Frozen: a
                                               rerun checks the file instead of rewriting it
    external/alfworld_data/json_2.1.1/isac_blind/blind<c>/<task folder>/<trial>/   links to each game's files

Stage 2, in the container (CPU), from interlat/:
  python /work/ISAC/scripts/alfworld/blind_games.py texts
    data/alfworld/blind/tasks.jsonl            qid, split (= group), chunk, game, task: the room and task text
                                               as the rollout environment gives it (prep.py --tasks_file)
"""
import argparse
import csv
import glob
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ISAC = os.path.abspath(os.path.join(HERE, "..", ".."))
GAMES = os.path.join(ISAC, "external", "alfworld_data", "json_2.1.1")
LIST = os.path.join(ISAC, "results", "alfworld-4b-gate", "blind_games.csv")
FIELDS = ["qid", "group", "chunk", "game", "task_folder", "type", "eto_id"]
CHUNKS = 3
PREFIX = {"validation": "val", "left_out_train": "lot", "valid_train": "vtr"}


def on_disk(split):
    """{(task folder, trial): path below json_2.1.1} of the games that have a game file."""
    out = {}
    for p in glob.glob(os.path.join(GAMES, split, "*", "*", "game.tw-pddl")):
        task, trial = p.split(os.sep)[-3:-1]
        out[(task, trial)] = f"{split}/{task}/{trial}"
    return out


def build():
    eto = json.load(open(os.path.join(ISAC, "interlat", "datasets", "alfworld_dataset.json")))
    train_file = json.load(open(os.path.join(ISAC, "interlat", "data", "alfworld", "train", "full", "data_nogoal.json")))
    assert [g["id"] for g in train_file] == [g["id"] for g in eto], "the training file is not the ETO file's games in order"
    key = {g["id"]: tuple(g["game_file"].rstrip("/").split("/")[-2:]) for g in eto}

    # the trainer's split (data_processor.py, eval_ratio 0.05 as scripts/bird/pod_train.sh passes it)
    rng = random.Random(42)
    shuffled = list(train_file)
    rng.shuffle(shuffled)
    val_ids = [g["id"] for g in shuffled[: max(1, int(len(shuffled) * 0.05))]]

    train, vtrain = on_disk("train"), on_disk("valid_train")
    eto_keys = set(key.values())
    groups = {
        "validation": sorted((train[key[i]], i) for i in val_ids),
        "left_out_train": sorted((train[k], "") for k in train if k not in eto_keys),
        "valid_train": sorted((vtrain[k], "") for k in vtrain),
    }
    assert not (set(vtrain) & set(train)) and not (set(vtrain) & eto_keys), "valid_train overlaps the training games"
    played = set(on_disk("valid_seen")) | set(on_disk("valid_unseen"))
    rows = []
    for group, games in groups.items():
        for n, (game, eto_id) in enumerate(games):
            task = game.split("/")[1]
            rows.append({"qid": f"{PREFIX[group]}_{n:03d}", "group": group, "game": game, "task_folder": task,
                         "type": task.split("-")[0], "eto_id": eto_id})
    keys = [tuple(r["game"].split("/")[1:]) for r in rows]
    assert len(set(keys)) == len(rows) and not (set(keys) & played), "a game is listed twice or was already played"
    trained = eto_keys - {key[i] for i in val_ids}
    assert not (set(keys) & trained), "a listed game was used for weight updates"

    folders = sorted({r["task_folder"] for r in rows})
    random.Random(7).shuffle(folders)
    chunk = {f: i % CHUNKS for i, f in enumerate(folders)}
    for r in rows:
        r["chunk"] = chunk[r["task_folder"]]
    return rows


def stage_list():
    rows = build()
    text = [[str(r[f]) for f in FIELDS] for r in rows]
    if os.path.exists(LIST):
        old = [[r[f] for f in FIELDS] for r in csv.DictReader(open(LIST))]
        assert old == text, f"{LIST} is frozen and differs from what this script builds now"
        print(f"{LIST}: unchanged, {len(rows)} games")
    else:
        os.makedirs(os.path.dirname(LIST), exist_ok=True)
        with open(LIST, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            w.writerows(text)
        print(f"wrote {len(rows)} games -> {LIST}")
    made = 0
    for r in rows:
        src = os.path.join(GAMES, r["game"])
        dst = os.path.join(GAMES, "isac_blind", f"blind{r['chunk']}", *r["game"].split("/")[1:])
        os.makedirs(dst, exist_ok=True)
        for fn in os.listdir(src):
            link = os.path.join(dst, fn)
            if not os.path.lexists(link):
                os.symlink(os.path.relpath(os.path.join(src, fn), dst), link)  # relative: host and container
                made += 1
            assert os.path.exists(link), link
    for g in PREFIX:
        sub = [r for r in rows if r["group"] == g]
        print(f"  {g:15s} {len(sub):4d} games, {len({r['task_folder'] for r in sub}):4d} task folders")
    for c in range(CHUNKS):
        sub = [r for r in rows if r["chunk"] == c]
        print(f"  blind{c}: {len(sub)} games ({', '.join(str(sum(r['group'] == g for r in sub)) + ' ' + g for g in PREFIX)})")
    print(f"  game folders under {os.path.join(GAMES, 'isac_blind')} ({made} new links)")


def stage_texts(out):
    sys.path.insert(0, os.path.join(ISAC, "interlat", "eval", "alfworld", "eval_agent"))
    import main as rollout  # eval_agent/main.py: the loader the rollout itself uses

    rows = list(csv.DictReader(open(LIST)))
    by_key = {tuple(r["game"].split("/")[1:]): r for r in rows}
    old = {}
    for l in open(os.path.join("data", "alfworld", "collect", "full", "questions.jsonl")):
        q = json.loads(l)
        if q["split"] == "train":
            old[q["qid"]] = q["task"]
    got, same = {}, 0
    for c in range(CHUNKS):
        tasks, n = rollout.tasks.AlfWorldTask.load_tasks(f"blind{c}", 1, -1)
        assert n == sum(int(r["chunk"]) == c for r in rows), f"blind{c}: the environment finds {n} games"
        for t in tasks:
            game = t.game_file.split("json_2.1.1/")[-1]            # isac_blind/blind<c>/<task>/<trial>/game.tw-pddl
            r = by_key[tuple(game.split("/")[2:4])]
            assert int(r["chunk"]) == c and r["qid"] not in got, game
            text = t.observation
            assert text.count("Your task is to: ") == 1 and "\n\n" not in text, (r["qid"], text[-200:])
            got[r["qid"]] = {"qid": r["qid"], "split": r["group"], "chunk": c, "game": game, "task": text}
            same += r["eto_id"] != "" and old[r["eto_id"]] == text
        print(f"blind{c}: {n} games read", flush=True)
    assert len(got) == len(rows), f"{len(got)} of {len(rows)} games read"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(got[r["qid"]]) + "\n")
    os.replace(out + ".tmp", out)
    n_val = sum(r["eto_id"] != "" for r in rows)
    texts = {}
    for q in got.values():
        texts.setdefault((q["chunk"], q["task"]), []).append(q["qid"])
    print(f"wrote {len(got)} task texts -> {out}; {len(texts)} distinct")
    print(f"validation games whose text equals the one the sender saw in the first collection: {same} of {n_val}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["list", "texts"])
    ap.add_argument("--out", default="data/alfworld/blind/tasks.jsonl")
    a = ap.parse_args()
    stage_list() if a.stage == "list" else stage_texts(a.out)
