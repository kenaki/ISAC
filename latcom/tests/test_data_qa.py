from latcom import data_qa as D


def row(i, q, a, titles, sents, sf):
    return dict(id=str(i), question=q, answer=a,
                supporting_facts=dict(title=[t for t, _ in sf], sent_id=[s for _, s in sf]),
                context=dict(title=titles, sentences=sents))


ROWS = [
    row(1, "Who directed Film A?", "yes", ["A", "B"], [["A is a film."], ["B."]], [("A", 0)]),
    row(2, "Who directed Film A?", "Jane Roe", ["A", "B", "C"],
        [["A is a film.", "It was directed by Jane Roe."], ["B is a city."], ["C is a dog."]], [("A", 1), ("B", 0)]),
    row(3, "Is it?", "No", ["A"], [["x."]], [("A", 0)]),
    row(4, "Which year?", "1999", ["P", "Q"], [["P was founded in 1999."], ["Q."]], [("P", 0)]),
    row(5, "Which city?", "The Paris", ["P", "Q", "R"], [["P."], ["Q is in Paris."], ["R."]], [("Q", 0)]),
]


def test_build_and_split():
    ex = D.build_examples(ROWS, 10)
    assert [e["id"] for e in ex] == ["2", "4", "5"]  # yes/no dropped
    e = ex[0]
    assert [g["title"] for g in e["gold"]] == ["A", "B"]
    assert [g["title"] for g in e["distractors"]] == ["C"]
    assert e["support"] == ["It was directed by Jane Roe.", "B is a city."]
    assert e["target"] == "Reasoning: It was directed by Jane Roe. B is a city.\nAnswer: Jane Roe"
    assert len(D.build_examples(ROWS, 2)) == 2


def test_normalize_match():
    assert D.normalize("The Quick, Brown fox!") == "quick brown fox"
    assert D.match("Jane Roe", "Reasoning: x\nAnswer: jane roe.")
    assert D.match("1999", "It was 1999")                      # no Answer: -> whole output
    assert not D.match("1999", "Answer: 2001\nnote 1999 earlier ... Answer: 2001")
    assert D.match("The Paris", "Answer: paris")
    assert not D.match("Paris", "Answer: London")
    assert not D.match("", "anything")


def test_prompts():
    ex = D.build_examples(ROWS, 10)[0]
    r = D.receiver_messages(ex["question"])
    assert ex["question"] in r[1]["content"] and "Evidence" not in r[1]["content"]
    rt = D.receiver_messages(ex["question"], ex["gold"])[1]["content"]
    assert "Evidence:\nA: A is a film. It was directed by Jane Roe." in rt and ex["question"] in rt
    s = D.sender_messages(ex["question"], ex["gold"] + ex["distractors"])[1]["content"]
    assert s.startswith("You are a reading agent.") and "C: C is a dog." in s and ex["question"] in s
    assert r[0]["role"] == "system" and "Qwen" in r[0]["content"]
