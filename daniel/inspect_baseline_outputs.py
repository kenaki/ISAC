#!/usr/bin/env python3
"""Print compact diagnostics for text/latent offline evaluation outputs."""

import argparse, json
from collections import Counter


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); args = ap.parse_args()
    for path in args.files:
        rows = [json.loads(x) for x in open(path) if x.strip()]
        print(f"\\n{path}: {len(rows)} rows")
        print("exact:", sum(r.get("exact", False) for r in rows) / max(len(rows), 1))
        print("normalized_match:", sum(r.get("normalized_match", False) for r in rows) / max(len(rows), 1))
        for row in rows[:3]:
            print(" target:", repr(row.get("target", "")[:160]))
            print(" output:", repr(row.get("prediction", "")[:160]))


if __name__ == "__main__": main()
