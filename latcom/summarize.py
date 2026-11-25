"""Accuracy +- SE per model and method from the baseline jsonl files (chunk 6 extends this)."""
import json
import math
from pathlib import Path

from latcom.common import read_jsonl

PAPER = {"text_mas": 89.40, "latent_mas": 88.10}   # LatentMAS paper, Qwen3-4B, GSM8K


def main(run_dir="latcom/runs/baselines_4b", out="results/latcom/baselines_gsm8k300.json"):
    res = {}
    for mdir in sorted(p for p in Path(run_dir).iterdir() if p.is_dir()):
        for f in sorted(mdir.glob("*.jsonl")):
            rows = read_jsonl(f)
            n = len(rows)
            if not n:
                continue
            p = sum(r["correct"] for r in rows) / n
            res.setdefault(mdir.name, {})[f.stem] = dict(
                n=n, acc=round(100 * p, 2), se=round(100 * math.sqrt(p * (1 - p) / n), 2),
                paper=PAPER.get(f.stem), mean_out_tokens=round(sum(r["out_tokens"] for r in rows) / n, 1))
    for model, ms in res.items():
        for m, v in ms.items():
            print(f"{model:16s} {m:11s} n={v['n']:3d} acc={v['acc']:.1f} +- {v['se']:.1f}  paper={v['paper']}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
