#!/usr/bin/env python3
"""Normalize ALFWorld trajectory JSON into planner and actor JSONL files."""

import argparse
from pathlib import Path
from alfworld_baseline_common import read_records, write_jsonl, row_id, prompt_messages, reasoning_target, actor_target


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    records = read_records(args.input)
    if args.limit:
        records = records[:args.limit]
    planner, actor = [], []
    skipped = 0
    for i, row in enumerate(records):
        try:
            planner.append({"id": row_id(row, i), "messages": prompt_messages(row, "reasoning"), "target": reasoning_target(row)})
            actor.append({"id": row_id(row, i), "messages": prompt_messages(row, "actor"), "target": actor_target(row)})
        except ValueError:
            skipped += 1
    if not planner:
        raise SystemExit("No usable records found. Expected task/conversations or task/plan/action fields.")
    out = Path(args.out_dir)
    write_jsonl(str(out / "reasoning.jsonl"), planner)
    write_jsonl(str(out / "actor.jsonl"), actor)
    print(f"Wrote {len(planner)} examples; skipped {skipped} records")


if __name__ == "__main__":
    main()
