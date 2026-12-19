from backend.app.references import LABELS, resolve, topic_history

ROUTER = {"anchors": {k: k for k in (*LABELS, "clarify")}}


def records_for(*topics):
    return [
        dict(kind="episodic", session_id="one", step=i + 1, intent=t)
        for i, t in reversed(list(enumerate(topics)))
    ]


def test_long_recall_respects_retention():
    rows = records_for("memory", "attention", *([None] * 57), "planning")
    assert topic_history(rows, 60) == ["memory", "attention", "planning"]
    for question, expected in [
        ("What was my first subject?", "memory"),
        ("What was the third topic?", "planning"),
        ("What did we talk about before planning?", "attention"),
        ("Which subject came after memory?", "attention"),
    ]:
        _, meta, answer = resolve(ROUTER, question, rows, 60)
        assert answer.source == "recap" and meta["intent"] == expected
    for incomplete in (rows[:-1], rows[1:], rows[:20] + rows[21:], []):
        assert (
            resolve(ROUTER, "what was the first topic", incomplete, 60)[2].source
            == "clarification"
        )


def test_ambiguous_reference_and_recaps():
    rows = records_for("memory", "followup", "planning", "memory", "focus", "memory")
    rows[0]["offered_topic"] = "memory"
    rows.insert(0, dict(kind="semantic", intent="attention"))
    assert topic_history(rows, 6) == ["memory", "planning", "memory", "focus"]
    assert (
        resolve(ROUTER, "Which topic came before focus?", rows, 6)[1]["intent"]
        == "memory"
    )
    for q in (
        "What came after memory?",
        "Which topic came after memory?",
        "What did we discuss before feedback?",
        "What was our fifth topic?",
    ):
        assert resolve(ROUTER, q, rows, 6)[2].source == "clarification"


def test_explicit_corrections_use_only_known_topics():
    assert (
        resolve(ROUTER, "Sorry, I meant study tips instead of focus", [], 0)[1][
            "intent"
        ]
        == "study"
    )
    for q in ("I meant memory not memory", "I meant train tickets not tokens"):
        assert resolve(ROUTER, q, [], 0)[2].source == "clarification"
