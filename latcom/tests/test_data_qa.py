"""Data builder without models: both corpora's rows, the match rule, prompts, the rationale helpers,
config sections and the id-keyed trajectory cache."""
import json

import numpy as np

from latcom import cache_traj, data_qa as D, rationales as R
from latcom.common import append_jsonl, load_section, parse_shard, read_logs


def hrow(i, q, a, titles, sents, sf):
    return dict(id=str(i), question=q, answer=a,
                supporting_facts=dict(title=[t for t, _ in sf], sent_id=[s for _, s in sf]),
                context=dict(title=titles, sentences=sents))


H = hrow(2, "Who directed Film A?", "Jane Roe", ["A", "B", "C"],
         [["A is a film.", "It was directed by Jane Roe.", "It won a prize."], ["B is a city."], ["C is a dog."]],
         [("A", 0), ("A", 1), ("B", 0)])
M = dict(id="2hop__1_2", question="Where was the author of X born?", answer="Lyon", answer_aliases=["Lyons"],
         answerable=True, question_decomposition=[],
         paragraphs=[dict(idx=0, title="X", paragraph_text="X is a book by Ann Poe.", is_supporting=True),
                     dict(idx=1, title="Noise", paragraph_text="Unrelated text.", is_supporting=False),
                     dict(idx=2, title="Ann Poe", paragraph_text="Ann Poe was born in Lyon.", is_supporting=True)])


def test_hotpot_example():
    e = D.make_hotpot_example(H)
    assert e["source"] == "hotpotqa" and e["aliases"] == []
    assert [g["title"] for g in e["gold"]] == ["A", "B"] and [g["title"] for g in e["distractors"]] == ["C"]
    assert e["gold"][0]["text"] == "A is a film. It was directed by Jane Roe. It won a prize."
    # supporting sentences grouped by document, in annotation order; the unmarked sentence is left out
    assert e["support"] == [{"title": "A", "text": "A is a film. It was directed by Jane Roe."},
                            {"title": "B", "text": "B is a city."}]
    yn = D.make_hotpot_example(hrow(1, "Is A a film?", "yes", ["A"], [["A is a film."]], [("A", 0)]))
    assert D.is_yes_no(yn) and not D.is_yes_no(e)          # yes/no questions are kept, only flagged


def test_musique_example():
    e = D.make_musique_example(M)
    assert e["source"] == "musique" and e["aliases"] == ["Lyons"]
    assert [g["title"] for g in e["gold"]] == ["X", "Ann Poe"] and [g["title"] for g in e["distractors"]] == ["Noise"]
    assert e["support"] == e["gold"]                       # MuSiQue labels whole paragraphs


def test_normalize_match():
    assert D.normalize("The Quick, Brown fox!") == "quick brown fox"
    assert D.match("Jane Roe", "Reasoning: x\nAnswer: jane roe.")
    assert D.match("1999", "It was 1999")                      # no Answer: -> whole output
    assert not D.match("1999", "Answer: 2001\nnote 1999 earlier ... Answer: 2001")
    assert D.match("The Paris", "Answer: paris")
    assert not D.match("Paris", "Answer: London")
    assert not D.match("", "anything")
    assert not D.match("art", "Answer: a party")               # whole words, not substrings
    assert D.match("Ariel Ramírez", "It was Ariel Ramirez.")   # accents are folded
    assert D.match("Lyon", "Answer: Lyons", aliases=["Lyons"]) and not D.match("Lyon", "Answer: Lyons")
    # yes/no: the first standalone yes/no word after the last "Answer:" decides
    assert D.match("no", "They are different people.\nAnswer: No, they are not.")
    assert not D.match("no", "I do not know another one. Answer: yes")
    assert not D.match("yes", "It is unknown.")                # "unknown" holds no standalone yes/no
    assert D.match("yes", "Yes. Both are films, no doubt.") and not D.match("no", "Yes. Both are films, no doubt.")


def test_prompts_and_target():
    e = D.make_hotpot_example(H)
    r = D.receiver_messages(e["question"])
    assert e["question"] in r[1]["content"] and "Evidence" not in r[1]["content"]
    rt = D.receiver_messages(e["question"], e["gold"])[1]["content"]
    assert "Evidence:\nA: A is a film. It was directed by Jane Roe." in rt and e["question"] in rt
    s = D.sender_messages(e["question"], e["gold"] + e["distractors"])[1]["content"]
    assert s.startswith("You are a reading agent.") and "C: C is a dog." in s and e["question"] in s
    assert r[0]["role"] == "system" and "Qwen" in r[0]["content"]
    assert D.target_text(" It was her. ", "Jane Roe") == "Reasoning: It was her.\nAnswer: Jane Roe"   # Eq. 19


def test_rationale_helpers(tmp_path):
    e = D.make_hotpot_example(H)
    user = R.writer_messages(e, "support")[1]["content"]
    assert user.endswith("Answer: Jane Roe\nRationale:") and "It won a prize." not in user   # E+ = support only
    assert "It won a prize." in R.writer_messages(e, "gold")[1]["content"]
    assert "1844–1846" in user                                    # the paper's Figure 10 example is in the prompt
    assert R.clean(" Rationale: A is a film.  It was\ndirected by Jane Roe.\nAnswer: Jane Roe") == \
        "A is a film. It was directed by Jane Roe."
    assert R.clean("First paragraph.\n\nSecond paragraph.") == "First paragraph."
    kept = [dict(e, id=str(i)) for i in range(10)]
    done = {str(i): dict(ok=i != 3, rationale=f"r{i}") for i in range(10)}   # main() sets ok from the flags
    n = R.assemble(tmp_path, "train", kept, done, dict(seed=0, stage1_frac=0.5))
    s1 = [json.loads(x) for x in (tmp_path / "qa" / "train_s1.jsonl").read_text().splitlines()]
    s2 = [json.loads(x) for x in (tmp_path / "qa" / "train_s2.jsonl").read_text().splitlines()]
    assert n == {"train_s1.jsonl": 4, "train_s2.jsonl": 5}             # 9 accepted rows, round(4.5) = 4
    assert not {r["id"] for r in s1} & {r["id"] for r in s2} and "3" not in {r["id"] for r in s1 + s2}
    assert s1[0]["target"] == f"Reasoning: {s1[0]['rationale']}\nAnswer: Jane Roe"
    assert R.assemble(tmp_path, "dev", kept, done, {}) == {"dev.jsonl": 9}


def test_rationale_opt_out():
    e = D.make_hotpot_example(H)
    on, off = R.writer_messages(e, "support", True)[1]["content"], R.writer_messages(e, "support")[1]["content"]
    assert R.OPT_OUT_RULE in on and R.OPT_OUT not in off
    assert off.count("one paragraph.\n\nQuestion:") == 1                # the prompt without the rule is unchanged
    assert R.prompt_id(True) != R.prompt_id(False)                     # old log lines are not reused on resume
    for raw in ["NOT SUPPORTED", "Not supported.", "Rationale: NOT SUPPORTED", "The facts are... NOT SUPPORTED"]:
        assert R.is_opt_out(raw), raw
    assert not R.is_opt_out("A is a film. The claim that B is a city is not supported, so the answer is Jane Roe.")
    tok = lambda s: len(s.split())
    kw = dict(model="m", pid="p", opt_out=True, n_tokens=tok)
    r = R.log_row(e, "NOT SUPPORTED", "NOT SUPPORTED", False, "support", **kw)
    assert r["unsupported"] and r["finished"] and r["rationale"] == "" and r["evidence"] == "support"
    assert not R.accept(r) and R.drop_reason(r) == "unsupported"
    r = R.log_row(e, "A was directed by Jane Roe.", "A was directed by Jane Roe.", True, "gold", retry_of="support", **kw)
    assert R.accept(r) and r["retry_of"] == "support" and r["evidence"] == "gold" and r["has_answer"]
    off_row = R.log_row(e, "NOT SUPPORTED", "NOT SUPPORTED", True, "support", **dict(kw, opt_out=False))
    assert not off_row["unsupported"] and R.drop_reason(dict(off_row, rationale="")) == "empty"
    nosup = dict(e, support=[])                                         # a row without annotations uses gold
    assert R.evidence_of(nosup, "support")[0] == "gold"


def test_unseen_terms():
    ev = "Arthur's Magazine (1844–1846) was published in Philadelphia. Ariel Ramírez was a composer."
    assert R.unseen_terms("Therefore, Arthur's Magazine was published in 1844 by Ariel Ramirez.", ev) == []
    assert R.unseen_terms("Since Bob Smith was born in 1950, it was in Philadelphia.", ev) == ["bob", "smith", "1950"]
    assert R.unseen_terms("Saudi Arabia is north of Israel.", "Saudi Arabia ... Israel") == []   # relations are invisible
    assert R.unseen_terms("Given that, Chelsea’s first win and Mozart's father.", "Chelsea won. Mozart.") == []


def test_rationale_quality_and_review():
    e = D.make_hotpot_example(H)
    kept = [dict(e, id=str(i)) for i in range(6)] + [dict(D.make_musique_example(M), id="m")]
    base = dict(rationale="A was directed by Jane Roe.", raw="", finished=True, unsupported=False, tokens=7,
                has_answer=True, yes_no=False, evidence="support", unseen=[], model="m", prompt="p")
    done = {str(i): dict(base) for i in range(6)}
    done["1"] = dict(base, rationale="", raw="NOT SUPPORTED", unsupported=True, has_answer=False, tokens=0,
                     evidence="gold", retry_of="support")                    # opted out twice: dropped
    done["2"] = dict(base, evidence="gold", retry_of="support")               # rescued by the gold documents
    done["3"] = dict(base, finished=False)                                    # cut off
    done["4"] = dict(base, unseen=["bob"])
    done["m"] = dict(base, rationale="", raw="NOT SUPPORTED", unsupported=True, has_answer=False, tokens=0)
    for r in done.values():
        r["ok"] = R.accept(r)
    q = R.quality(kept, done)
    assert q["kept_rows"] == 7 and q["accepted"] == 4 and q["dropped"] == {"unsupported": 2, "cut_off": 1}
    assert q["all"]["opted_out_first"] == 3 and q["all"]["rescued_by_fallback"] == 1
    assert q["by_source"]["hotpotqa"]["dropped_unsupported"] == 1 and q["by_source"]["musique"]["accepted"] == 0
    assert q["evidence_of_accepted"] == {"support": 3, "gold": 1} and q["unseen_terms"]["rows"] == 1
    json.dumps(q)
    md = R.review(kept, done, n=2)
    assert "## Dropped: the writer said NOT SUPPORTED twice (2)" in md and "## Rescued by the fallback evidence (1)" in md
    assert "`bob`" in md and "Who directed Film A?" in md


def test_filter_quality(tmp_path):
    from latcom import filter_qa
    e, yn = D.make_hotpot_example(H), D.make_hotpot_example(hrow(1, "Is A a film?", "yes", ["A"], [["A is a film."]], [("A", 0)]))
    m = D.make_musique_example(M)
    log = lambda c, a, i: dict(id=c["id"], source=c["source"], alone_ok=a, info_ok=i)
    seen = [(e, log(e, False, True)), (yn, log(yn, True, None)), (m, log(m, False, False))]
    filter_qa.write_quality(tmp_path, "dev", [e, yn, m], seen, [e], "text")
    q = json.loads((tmp_path / "quality" / "filter_dev.json").read_text())
    assert q["all"] == dict(filtered=3, solved_alone=1, solved_alone_pct=33.3, unanswerable_with_info=1,
                            unanswerable_with_info_pct=33.3, passed=1, passed_pct=33.3)
    assert q["by_source"]["musique"]["passed"] == 0 and q["yes_no"]["solved_alone"] == 1 and q["kept"] == 1


def test_config_sections(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model: m\nsubset: 1\ndata:\n  subset: 5\n  filter_info: text\ntrain:\n  subset: 9\n")
    assert load_section(p, "data") == dict(model="m", subset=5, filter_info="text")
    assert load_section(p, "train", dict(subset=None, model="x"), ["lr=0.1"]) == dict(model="x", subset=9, lr=0.1)
    assert load_section(p, "pivot") == dict(model="m", subset=1)


def test_traj_cache_by_id(tmp_path):
    cfg = dict(model="org/Tiny-Model", traj_dir=str(tmp_path))
    npy, ids = cache_traj.traj_paths(cfg, "dev")
    assert npy == tmp_path / "Tiny-Model" / "dev.npy"
    npy.parent.mkdir(parents=True)
    np.save(npy, np.arange(3 * 2 * 4, dtype=np.float16).reshape(3, 2, 4))
    ids.write_text(json.dumps(["b", "a", "c"]))
    arr, row = cache_traj.load_traj(cfg, "dev")
    assert row == {"b": 0, "a": 1, "c": 2} and arr[row["a"]][0, 0] == 8


def test_shares_for_several_gpus(tmp_path):
    """`--shard i/N`: each process logs to its own file; a reader sees the main log and every piece."""
    import pytest
    assert parse_shard(None) == (0, 1) and parse_shard("2/4") == (2, 4)
    with pytest.raises(SystemExit):
        parse_shard("4/4")
    append_jsonl(tmp_path / "train.jsonl", [dict(id="a", info="text")])
    append_jsonl(tmp_path / "train.0of2.jsonl", [dict(id="b", info="text"), dict(id="x", info="latent")])
    append_jsonl(tmp_path / "train.1of2.jsonl", [dict(id="c", info="text")])
    append_jsonl(tmp_path / "train_s1.jsonl", [dict(id="other", info="text")])      # another split's file
    append_jsonl(tmp_path / "dev.jsonl", [dict(id="d", info="text")])
    assert set(read_logs(tmp_path, "train", lambda r: r["info"] == "text")) == {"a", "b", "c"}
    assert set(read_logs(tmp_path, "dev")) == {"d"}
