"""Single agent / LatentMAS / TextMAS on the fixed GSM8K-300 subset, one record per question.

  python -m latcom.run_baselines --config latcom/configs/baselines_4b.yaml
  python -m latcom.run_baselines --config latcom/configs/smoke.yaml --subset 8
Writes <out_dir>/<model-tag>/<method>.jsonl; reruns skip idx already present.
Any config key can be overridden with --model, --task, --methods, --subset, --set key=value.
"""
import argparse
import json
from pathlib import Path

import torch

from latcom import lmas
from latcom.common import append_jsonl, load_config, read_jsonl, set_seed, subset_indices

N_TEST = {"gsm8k": 1319}


def model_tag(model):
    return model.split("/")[-1].lower()


def subset_file(task, n_total, n, seed, path):
    """The saved subset (written once, then read back so every run uses the same indices)."""
    p = Path(path)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(subset_indices(n_total, n, seed)))
    return json.loads(p.read_text())


def run(cfg):
    task = cfg.get("task", "gsm8k")
    set_seed(cfg.get("seed", 42))
    items_all = list(getattr(lmas.data, f"load_{task}")("test"))
    idxs = subset_file(task, len(items_all), 300, 0, cfg.get("subset_file", f"latcom/configs/subsets/{task}_test_300.json"))
    idxs = idxs[: cfg["subset"]] if cfg.get("subset") else idxs
    out = Path(cfg.get("out_dir", "latcom/runs/baselines_4b")) / model_tag(cfg["model"])
    methods = cfg["methods"].split(",") if isinstance(cfg["methods"], str) else cfg["methods"]
    bs = cfg.get("batch", 20)
    wrapper, args = lmas.load_wrapper(cfg["model"], task, max_new_tokens=cfg.get("max_new_tokens", 2048),
                                      latent_steps=cfg.get("latent_steps", 40), generate_bs=bs)
    for method in methods:
        path = out / f"{method}.jsonl"
        done = {r["idx"] for r in read_jsonl(path)}
        todo = [i for i in idxs if i not in done]
        m = lmas.method_for(method, wrapper, args)
        for s in range(0, len(todo), bs):
            chunk = todo[s:s + bs]
            res = m.run_batch([items_all[i] for i in chunk])
            rows = [dict(task=task, idx=i, method=method, gold=r["gold"], prediction=r["prediction"],
                         correct=bool(r["correct"]), out_tokens=n, raw_prediction=r["raw_prediction"])
                    for i, r, n in zip(chunk, res, wrapper.last_out_tokens)]
            append_jsonl(path, rows)
            print(f"{model_tag(cfg['model'])} {method}: {len(done) + s + len(chunk)}/{len(idxs)} "
                  f"acc_batch={sum(r['correct'] for r in rows) / len(rows):.2f}", flush=True)
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--model")
    ap.add_argument("--task")
    ap.add_argument("--methods")
    ap.add_argument("--subset", type=int, help="first N of the 300")
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides")
    a = ap.parse_args()
    cfg = load_config(a.config, dict(model=a.model, task=a.task, methods=a.methods, subset=a.subset))
    cfg.update(load_config(None, a.set))
    run(cfg)


if __name__ == "__main__":
    main()
