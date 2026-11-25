"""Small helpers shared by every latcom script: config, seed, jsonl, paired stats, subsets."""
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def _parse(v):
    try:
        return yaml.safe_load(v)
    except yaml.YAMLError:
        return v


def load_config(path=None, overrides=None):
    """YAML file (or {}) updated by overrides: a dict, or a list of 'key=value' strings."""
    cfg = yaml.safe_load(Path(path).read_text()) if path else {}
    cfg = cfg or {}
    if isinstance(overrides, dict):
        cfg.update({k: v for k, v in overrides.items() if v is not None})
    else:
        for kv in overrides or []:
            k, v = kv.split("=", 1)
            cfg[k] = _parse(v)
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def append_jsonl(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        for r in rows if isinstance(rows, list) else [rows]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def paired_z(a_correct, b_correct):
    """McNemar-style sign test on paired 0/1 outcomes: z = (a_only - b_only) / sqrt(a_only + b_only)."""
    assert len(a_correct) == len(b_correct)
    a_only = sum(1 for a, b in zip(a_correct, b_correct) if a and not b)
    b_only = sum(1 for a, b in zip(a_correct, b_correct) if b and not a)
    n = a_only + b_only
    return dict(a_only=a_only, b_only=b_only, z=(a_only - b_only) / math.sqrt(n) if n else 0.0)


def subset_indices(n_total, n, seed=0):
    return sorted(random.Random(seed).sample(range(n_total), n))
