"""Interlat on ALFWorld: build the eval-game set the repo's agent expects.

Run from the root of an Interlat clone (github.com/XiaoDu-flying/Interlat), or pass --repo.
Needs ALFWORLD_DATA and ALFWORLD_CACHE_PATH set (the Spark container sets both).

build-eval-set
    eval/alfworld/eval_agent/main.py looks each game's latents up by its task text,
    loader.id_to_data[state.history[2]['content']], where history[2] is the env's first
    observation (welcome line dropped, paragraphs joined by "\\n"). A missing key is a
    KeyError, so the collected eval set must hold exactly those strings. This walks the
    env once per split, no model, and writes the collector's input JSON:
    conversations[2] is that observation (the only turn the collector reads).

pack-eval
    The agent loads its latents with datasets.load_dataset(path, split=TEST) for
    --split dev (seen) and split=VALIDATION for --split test (unseen). This copies the two
    collected parquets into one folder as test.parquet / validation.parquet and checks
    that every eval game's text is a key, after the loader's own "\\n\\n" -> "\\n" step.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

# --split name in eval_agent/main.py -> our file stem and the HF split the loader reads
SPLITS = {"dev": ("seen", "test"), "test": ("unseen", "validation")}


def walk_split(split):
    """Every game's task text, in the order load_tasks yields them."""
    from tasks import AlfWorldTask

    gen, n = AlfWorldTask.load_tasks(split, 1)
    return [(t.game_file, t.observation) for t in gen]


def build_eval_set(args):
    instruction = (Path(args.repo) / "eval/alfworld/eval_agent/prompt/instructions/alfworld_inst.txt").read_text()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, (name, _) in SPLITS.items():
        games = walk_split(split)
        texts = [obs for _, obs in games]
        n_files, n_texts = len({g for g, _ in games}), len(set(texts))
        print(f"{name}: {len(games)} games, {n_files} distinct game files, {n_texts} distinct task texts")
        if n_files != len(games):
            raise SystemExit(f"{name}: the env repeated a game before covering the split")
        rows = [{
            "id": f"{name}_{i}",
            "game_file": game,
            "conversations": [
                {"from": "human", "value": instruction},
                {"from": "gpt", "value": "OK"},
                {"from": "human", "value": obs},
            ],
        } for i, (game, obs) in enumerate(games)]
        path = out / f"alfworld_eval_{name}.json"
        path.write_text(json.dumps(rows, indent=1))
        print(f"  -> {path}\n  e.g. {texts[0]!r}")


def pack_eval(args):
    from datasets import load_dataset

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, (name, hf_split) in SPLITS.items():
        src = Path(args.collected_prefix + name) / "data.parquet"
        shutil.copyfile(src, out / f"{hf_split}.parquet")
        ds = load_dataset(str(out), split=hf_split)
        keys = {t.replace("\n\n", "\n") for t in ds["task"]}
        games = walk_split(split)
        missing = [obs for _, obs in games if obs not in keys]
        empty = sum(1 for p in ds["plan"] if not p.strip())
        print(f"{name} (--split {split}, HF split {hf_split}): {len(ds)} rows, "
              f"{len(games) - len(missing)}/{len(games)} games found, {empty} empty plans")
        if missing:
            raise SystemExit(f"{name}: {len(missing)} games have no latents, e.g. {missing[0]!r}")
    print(f"OK: pass --dataset_path {out} to eval_agent/main.py")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".", help="Interlat clone root")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-eval-set", help="walk the env -> collector input JSON for the seen and unseen games")
    b.add_argument("--out_dir", default="datasets")

    p = sub.add_parser("pack-eval", help="collected seen/unseen latents -> the folder eval_agent/main.py loads")
    p.add_argument("--collected_prefix", default="data/alfworld_eval_",
                   help="collector output dirs are <prefix>seen and <prefix>unseen")
    p.add_argument("--out", default="data/alfworld_eval")

    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.repo).resolve() / "eval/alfworld/eval_agent"))
    build_eval_set(args) if args.cmd == "build-eval-set" else pack_eval(args)


if __name__ == "__main__":
    main()
