"""Cache sender trajectories for Stage 1: one frozen sender reads the gold documents and the question.

  python -m latcom.cache_traj --config latcom/configs/paper/data.yaml --split train_s1     # then --split dev
Reads <qa_dir>/<split>.jsonl. Writes <traj_dir>/<model-tag>/<split>.npy (float16 [N, steps, d]) and
<split>.ids.json (the question id of each row). Rows are looked up by id (`load_traj`), so the cache does not
depend on the order of the qa file.
Resumable: shards of `shard_size` rows are written as <split>.<hash>.shardNNN.npy and skipped when present; the
hash is of the id list, so shards of an older qa file are never reused. When every shard exists they are
joined and removed.
Several GPUs: `--shard i/N` computes every N-th shard file and stops; a last run without --shard joins them.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from latcom import data_qa, lmas
from latcom.common import load_section, parse_shard, read_jsonl
from latcom.sender import rollout


def model_tag(model):
    return model.rstrip("/").split("/")[-1]


def traj_paths(cfg, split):
    d = Path(cfg.get("traj_dir") or cfg.get("out_dir") or "latcom/data/paper/traj") / model_tag(cfg["model"])
    return d / f"{split}.npy", d / f"{split}.ids.json"


def load_traj(cfg, split):
    """(array [N, steps, d] float16, memory-mapped; {question id: row index})."""
    npy, ids_path = traj_paths(cfg, split)
    ids = json.loads(ids_path.read_text())
    return np.load(npy, mmap_mode="r"), {i: k for k, i in enumerate(ids)}


def sender_prompts(rows):
    return [data_qa.sender_messages(r["question"], r["gold"]) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--model")
    ap.add_argument("--split", required=True, help="name of a file in <qa_dir>, e.g. train_s1 or dev")
    ap.add_argument("--subset", type=int, help="first N rows only")
    ap.add_argument("--shard", help="i/N: this process computes share i of N of the shard files (one process per GPU)")
    ap.add_argument("--set", nargs="*", help="extra key=value config overrides")
    a = ap.parse_args()
    cfg = load_section(a.config, "data", dict(model=a.model, subset=a.subset), a.set)
    mine, n_procs = parse_shard(a.shard)
    rows = read_jsonl(Path(cfg.get("qa_dir", "latcom/data/paper/qa")) / f"{a.split}.jsonl")
    if not rows:
        raise SystemExit(f"no rows in {cfg.get('qa_dir', 'latcom/data/paper/qa')}/{a.split}.jsonl")
    if cfg.get("subset"):
        rows = rows[:cfg["subset"]]
    ids = [r["id"] for r in rows]
    tag = hashlib.sha1(json.dumps(ids).encode()).hexdigest()[:8]
    npy, ids_path = traj_paths(cfg, a.split)
    npy.parent.mkdir(parents=True, exist_ok=True)
    bs, shard, steps = cfg.get("rollout_batch", 32), cfg.get("shard_size", 1000), cfg.get("latent_steps", 40)
    shards = [npy.parent / f"{a.split}.{tag}.shard{k:03d}.npy" for k in range((len(rows) + shard - 1) // shard)]
    if npy.exists() and ids_path.exists() and json.loads(ids_path.read_text()) == ids:
        print(f"{a.split}: {npy} is complete ({len(rows)} rows)", flush=True)
        return
    print(f"{a.split}: {len(rows)} rows, {len(shards)} shards -> {npy}", flush=True)

    wrapper = None
    t0, done = time.time(), 0
    for k, path in enumerate(shards):
        if path.exists() or k % n_procs != mine:
            continue
        if wrapper is None:
            wrapper, _ = lmas.load_wrapper(cfg["model"])
            t0 = time.time()
        part = rows[k * shard:(k + 1) * shard]
        order = sorted(range(len(part)), key=lambda i: len(data_qa.format_paragraphs(part[i]["gold"])))
        out = [None] * len(part)
        for i in range(0, len(part), bs):  # batches of similar length, written back in file order
            idx = order[i:i + bs]
            z = rollout(wrapper, sender_prompts([part[j] for j in idx]), steps=steps).float().cpu().numpy()
            for j, v in zip(idx, z.astype(np.float16)):
                out[j] = v
            done += len(idx)
            pos, rate = k * shard + i + len(idx), done / (time.time() - t0)
            print(f"shard {k} [{pos}/{len(rows)}] {rate:.2f} rows/s  ETA {(len(rows) - pos) / rate / 60:.1f} min",
                  flush=True)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, np.stack(out))
        tmp.rename(path)

    if n_procs > 1:
        print(f"{a.split} share {mine}/{n_procs}: done", flush=True)
        return
    first = np.load(shards[0], mmap_mode="r")
    arr = np.lib.format.open_memmap(npy.with_suffix(".tmp.npy"), mode="w+", dtype=np.float16,
                                    shape=(len(rows),) + first.shape[1:])
    n = 0
    for p in shards:  # one shard in memory at a time
        s = np.load(p)
        assert np.isfinite(s).all(), f"non-finite values in {p}"
        arr[n:n + len(s)] = s
        n += len(s)
    assert n == len(rows)
    arr.flush()
    del arr
    npy.with_suffix(".tmp.npy").rename(npy)
    ids_path.write_text(json.dumps(ids))
    for p in shards:
        p.unlink()
    print(f"wrote {npy} ({len(rows)} rows, {steps} steps), {ids_path}", flush=True)


if __name__ == "__main__":
    main()
