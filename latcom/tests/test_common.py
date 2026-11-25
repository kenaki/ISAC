from latcom.common import append_jsonl, load_config, paired_z, read_jsonl, subset_indices


def test_paired_z_hand_case():
    a = [1, 1, 1, 1, 0, 0, 1, 0]
    b = [0, 0, 0, 1, 1, 0, 1, 0]
    r = paired_z(a, b)
    assert (r["a_only"], r["b_only"]) == (3, 1)
    assert abs(r["z"] - 1.0) < 1e-9  # (3 - 1) / sqrt(4)
    assert paired_z([1, 0], [1, 0])["z"] == 0.0


def test_subset_indices_fixed():
    s = subset_indices(1319, 300, 0)
    assert len(s) == 300 and s == sorted(set(s)) and s == subset_indices(1319, 300, 0)


def test_config_and_jsonl(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("a: 1\nb: x\n")
    assert load_config(p, ["a=2", "c=[1, 2]"]) == {"a": 2, "b": "x", "c": [1, 2]}
    assert load_config(p, {"b": None, "d": 3}) == {"a": 1, "b": "x", "d": 3}
    j = tmp_path / "r.jsonl"
    append_jsonl(j, [{"i": 1}, {"i": 2}])
    append_jsonl(j, {"i": 3})
    assert [r["i"] for r in read_jsonl(j)] == [1, 2, 3]
