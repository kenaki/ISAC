"""eval_pivot and summarize: arm groups, oracle, the table from stub jsonl files, and a 0.6B run of a few arms
(untrained compressor) with resume and the checkpoint guard."""
import json
import sys
from pathlib import Path

import pytest

from latcom import eval_pivot, summarize
from latcom.common import append_jsonl, read_jsonl

SMOKE = "latcom/configs/smoke.yaml"
SMOKE_DATA = Path("latcom/data/smoke")  # built by `bash latcom/run_paper.sh smoke`


def test_expand_arms():
    assert eval_pivot.expand_arms("slots", [1, 7, 53]) == ["slots_right", "slots_wrong_s1", "slots_wrong_s7",
                                                           "slots_wrong_s53"]
    assert eval_pivot.expand_arms("no_ckpt", [1]) == ["alone", "text", "gold", "raw_right", "raw_wrong", "gsm_cache"]
    assert not any(eval_pivot.needs_ckpt(a) for a in eval_pivot.expand_arms("no_ckpt,gsm_alone", [1]))
    assert all(eval_pivot.needs_ckpt(a) for a in eval_pivot.expand_arms("slots,gsm_slots", [1]))
    with pytest.raises(SystemExit):
        eval_pivot.expand_arms("alone,nonsense", [1])


def _fake_run(tmp_path):
    """10 eval ids; slots right is correct on 6, each wrong shift on 1; text on 5."""
    ids = [f"q{i}" for i in range(10)]
    (tmp_path / "qa").mkdir()
    append_jsonl(tmp_path / "qa" / "dev.jsonl", [dict(id=i) for i in ids])
    piv = tmp_path / "pivot"
    for arm, n_ok, J in [("alone", 0, 2.0), ("text", 5, 1.5), ("gold", 10, 0.4), ("slots_right", 6, 1.0),
                         ("slots_wrong_s1", 1, 1.3), ("slots_wrong_s7", 1, 1.3), ("slots_wrong_s53", 1, 1.3)]:
        append_jsonl(piv / f"{arm}.jsonl", [dict(id=i, arm=arm, correct=k < n_ok, J=J, msg_size=64, out_tokens=10)
                                           for k, i in enumerate(ids)])
    return piv


def test_oracle(tmp_path):
    piv = _fake_run(tmp_path)
    eval_pivot.write_oracle(piv)
    rows = read_jsonl(piv / "oracle.jsonl")
    assert len(rows) == 10 and rows[0] == dict(id="q0", text_correct=True, latent_correct=True)
    assert sum(r["text_correct"] for r in rows) == 5 and sum(r["latent_correct"] for r in rows) == 6


def test_summarize_table(tmp_path):
    piv = _fake_run(tmp_path)
    out = tmp_path / "table.md"
    summarize.main(["--pivot_dir", str(piv), "--baselines_dir", str(tmp_path / "none"), "--qa_dir",
                    str(tmp_path / "qa"), "--n_select", "4", "--out", str(out),
                    "--baselines_out", str(tmp_path / "b.json")])
    md = out.read_text()
    assert "| raw_right | own Z, vectors | pending |" in md and "| gsm1_right | Base receiver + compressor | pending" in md
    assert "60.0 ± 15.5 (6/10)" in md and "33.3 ± 19.2 (2/6)" in md        # slots right: all, held out (q4..q9)
    assert "5/0, z = +2.24" in md                                        # right vs each wrong shift: 5 discordant
    assert "15/0, z = +3.87" in md and "continue to Stage 2" in md       # pooled: 3 x 5 pairs
    assert "ΔJ +0.300 ± 0.000" in md


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["eval_pivot", "--config", SMOKE, *argv])
    eval_pivot.main()


@pytest.mark.skipif(not (SMOKE_DATA / "traj" / "Qwen3-0.6B-Base" / "dev.npy").exists(),
                    reason="needs the smoke data: bash latcom/run_paper.sh smoke")
def test_qa_and_gsm_arms_06b(tmp_path, monkeypatch):
    out = str(tmp_path / "pivot")
    _run(monkeypatch, "--arms", "alone,raw_wrong,slots_right", "--ckpt", "init", "--subset", "2", "--out_dir", out)
    for arm, size in [("alone", 0), ("raw_wrong", 40), ("slots_right", 64)]:
        rows = read_jsonl(tmp_path / "pivot" / f"{arm}.jsonl")
        assert len(rows) == 2 and all(r["msg_size"] == size and r["J"] > 0 and r["out_tokens"] > 0 for r in rows)
    _run(monkeypatch, "--arms", "alone,slots_right", "--ckpt", "init", "--subset", "3", "--out_dir", out)
    assert len(read_jsonl(tmp_path / "pivot" / "alone.jsonl")) == 3            # resume: one new row only
    with pytest.raises(SystemExit):                                           # another checkpoint, same file
        _run(monkeypatch, "--arms", "slots_right", "--ckpt", str(tmp_path), "--subset", "3", "--out_dir", out)
    # GSM8K: sender trajectories cached into a temporary traj_dir
    _run(monkeypatch, "--arms", "gsm1_wrong", "--ckpt", "init", "--subset", "2", "--out_dir", out,
         "--set", f"traj_dir={tmp_path / 'traj'}", "gsm_max_new_tokens=8")
    ids = json.loads((tmp_path / "traj" / "Qwen3-0.6B-Base" / "gsm8k_math.ids.json").read_text())
    pool = json.loads(open("latcom/configs/subsets/gsm8k_test_300.json").read())
    assert ids == sorted({pool[0], pool[-1]})          # wrong sources of rows 0, 1 = pool[-1], pool[0]
    rows = read_jsonl(tmp_path / "pivot" / "gsm1_wrong.jsonl")
    assert [r["id"] for r in rows] == pool[:2] and all(r["out_tokens"] <= 8 for r in rows)
