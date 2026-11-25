"""Cache sender trajectories: one frozen sender reads the gold paragraphs + question (Stage 1).

  python -m latcom.cache_traj --config latcom/configs/traj_4b.yaml --split train
Writes <out_dir>/<model-tag>/<split>.npy (float16 [N, steps, d], row i = example i of <qa_dir>/<split>.jsonl)
and <split>.ids.json. Resumable: shards of `shard_size` rows are written as <split>.shardNNN.npy and skipped
when present; when every shard exists they are concatenated and removed.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from latcom import data_qa, lmas
from latcom.common import load_config, read_jsonl
from latcom.sender import rollout


def model_tag(model):
    return model.rstrip("/").split("/")[-1]


def traj_paths(cfg, split):
    d = Path(cfg.get("out_dir", "latcom/data/traj")) / model_tag(cfg["model"])
    return d / f"{split}.npy", d / f"{split}.ids.json"


def load_traj(cfg, split, ids=None):
    """(array [N, steps, d] float16, memory-mapped; ids). With `ids`, checks they match the cache's order."""
    npy, ids_path = traj_paths(cfg, split)
    cached = json.loads(ids_path.read_text())
    if ids is not None and cached[:len(ids)] != list(ids):
        raise ValueError(f"{ids_path} does not match the requested ids")
    return np.load(npy, mmap_mode="r"), cached


def sender_prompts(rows):
    return [data_qa.sender_messages(r["question"], r["gold"]) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--model")
    ap.add_argument("--split", choices=["train", "eval"], required=True)
    ap.add_argument("--subset", type=int, help="first N rows only")
    ap.add_argument("--batch_size", type=int)
    a = ap.parse_args()
    cfg = load_config(a.config, dict(model=a.model, subset=a.subset, batch_size=a.batch_size))
    rows = read_jsonl(Path(cfg.get("qa_dir", "latcom/data/qa")) / f"{a.split}.jsonl")
    if cfg.get("subset"):
        rows = rows[:cfg["subset"]]
    npy, ids_path = traj_paths(cfg, a.split)
    npy.parent.mkdir(parents=True, exist_ok=True)
    bs, shard, steps = cfg.get("batch_size", 32), cfg.get("shard_size", 1000), cfg.get("latent_steps", 40)
    shards = [npy.parent / f"{a.split}.shard{k:03d}.npy" for k in range((len(rows) + shard - 1) // shard)]
    print(f"{a.split}: {len(rows)} rows, {len(shards)} shards -> {npy}", flush=True)

    wrapper = None
    t0, done = time.time(), 0
    for k, path in enumerate(shards):
        if path.exists():
            continue
        if wrapper is None:
            wrapper, _ = lmas.load_wrapper(cfg["model"])
            t0 = time.time()
        part = rows[k * shard:(k + 1) * shard]
        out = []
        for i in range(0, len(part), bs):
            out.append(rollout(wrapper, sender_prompts(part[i:i + bs]), steps=steps).float().cpu().numpy()
                       .astype(np.float16))
            done += len(part[i:i + bs])
            pos, rate = k * shard + i + len(part[i:i + bs]), done / (time.time() - t0)
            print(f"shard {k} [{pos}/{len(rows)}] {rate:.2f} rows/s  ETA {(len(rows) - pos) / rate / 60:.1f} min",
                  flush=True)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, np.concatenate(out))
        tmp.rename(path)

    arr = np.concatenate([np.load(p) for p in shards])
    assert arr.shape[0] == len(rows) and np.isfinite(arr).all()
    np.save(npy, arr)
    ids_path.write_text(json.dumps([r["id"] for r in rows]))
    for p in shards:
        p.unlink()
    print(f"wrote {npy} {arr.shape} {arr.dtype}, {ids_path}", flush=True)


if __name__ == "__main__":
    main()
