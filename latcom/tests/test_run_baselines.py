"""run_baselines on Qwen3-0.6B-Base: subset file and resume."""
import json

from latcom import run_baselines
from latcom.common import read_jsonl, subset_indices

CFG = dict(model="Qwen/Qwen3-0.6B-Base", task="gsm8k", methods=["baseline"], subset=4, batch=4,
           max_new_tokens=16, latent_steps=2)


def test_committed_subset_file():
    idx = json.load(open("latcom/configs/subsets/gsm8k_test_300.json"))
    assert idx == subset_indices(1319, 300, 0) and len(idx) == 300 == len(set(idx))


def test_resume_adds_no_duplicates(tmp_path):
    cfg = dict(CFG, out_dir=str(tmp_path), subset_file=str(tmp_path / "s.json"))
    run_baselines.run(cfg)
    f = tmp_path / "qwen3-0.6b-base" / "baseline.jsonl"
    rows = read_jsonl(f)
    assert len(rows) == 4 and {"task", "idx", "method", "gold", "prediction", "correct", "out_tokens",
                               "raw_prediction"} <= rows[0].keys()
    run_baselines.run(cfg)
    assert len(read_jsonl(f)) == 4
    run_baselines.run(dict(cfg, subset=6))   # only the 2 new indices
    assert sorted(r["idx"] for r in read_jsonl(f)) == subset_indices(1319, 300, 0)[:6]
