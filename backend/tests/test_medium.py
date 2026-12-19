from backend.app.medium import respond_medium
from training.medium_data import cards

ROWS = tuple((d, tuple(q), a, b) for d, q, a, b in cards())


def test_all_medium_prompts_and_followups():
    assert len(ROWS) >= 90
    for domain, prompts, answer, detail in ROWS:
        for prompt in prompts:
            first, route = respond_medium(ROWS, prompt, [], 0)
            assert first.text == answer
            assert route["intent"] == domain
        record = dict(kind="episodic", subject=first.subject, step=1)
        assert respond_medium(ROWS, "tell me more", [record], 1)[0].text == detail
        assert (
            respond_medium(ROWS, "tell me more", [record], 2)[0].source
            == "clarification"
        )


def test_medium_boundaries():
    for prompt in [
        "capital of Mars",
        "what is the capital of India in 1800",
        "tell me more",
        "why is the sky red",
        "what does DNA cost",
    ]:
        assert respond_medium(ROWS, prompt, [], 0)[0].source == "clarification"


def test_named_switch():
    first = respond_medium(ROWS, "Could you explain gravity?", [], 0)[0]
    record = dict(kind="episodic", subject=first.subject, step=1)
    answer, route = respond_medium(ROWS, "What is the capital of Canada?", [record], 1)
    assert "Ottawa" in answer.text
    assert route == dict(intent="geography", decision="matched")
