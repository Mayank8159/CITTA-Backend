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


def test_expansion_and_unseen_separation():
    from training.medium_cases import OUTSIDE, UNSEEN
    from training.medium_expand import expanded, variants

    def clean(text):
        return text.lower().strip("?!.")

    rows = list(expanded())
    prompts = [clean(v) for d, qs, _, _ in rows for q in qs for v in variants(q, d)]
    assert len(rows) == 120
    assert len(prompts) == len(set(prompts)) == 2784
    assert not set(prompts).intersection(clean(q) for q, _ in UNSEEN)
    assert not set(prompts).intersection(clean(q) for q in OUTSIDE)


def test_expanded_knowledge_and_context():
    from training.medium_cases import OUTSIDE
    from training.medium_expand import expanded

    rows = tuple((d, tuple(q), a, b) for d, q, a, b in expanded())
    for domain, prompts, answer, detail in rows:
        for prompt in prompts:
            first, route = respond_medium(rows, prompt, [], 0, expanded=True)
            assert route["intent"] == domain and first.source != "clarification"
        record = dict(kind="episodic", subject=first.subject, step=1)
        assert (
            respond_medium(rows, "go on", [record], 1, expanded=True)[0].text == detail
        )
    for prompt in OUTSIDE:
        assert (
            respond_medium(rows, prompt, [], 0, expanded=True)[0].source
            == "clarification"
        )
    assert (
        "Japan"
        in respond_medium(
            rows, "Which country has Tokyo as its capital?", [], 0, expanded=True
        )[0].text
    )
    assert respond_medium(ROWS, "What is friction?", [], 0)[0].source == "clarification"


def test_learned_topic_requires_evidence_and_separation():
    import torch

    samples = (
        ("science", ("what is gravity", "gravity"), "Attraction", "Orbit"),
        ("science", ("what is friction", "friction"), "Resistance", "Shoes"),
    )
    matcher = dict(
        vocab={"gravity": 0, "friction": 1},
        coef=torch.eye(2) * 3,
        bias=torch.zeros(2),
        idf=torch.ones(2),
        labels=["0", "1"],
        min_gap=0.65,
    )
    prompt = "I would like to know about gravity"
    assert respond_medium(samples, prompt, [], 0)[0].source == "clarification"
    hit, _ = respond_medium(samples, prompt, [], 0, matcher=matcher)
    assert hit.text == "Attraction"
    prior = dict(kind="episodic", subject=hit.subject, step=1)
    assert (
        respond_medium(samples, "go on", [prior], 1, matcher=matcher)[0].text == "Orbit"
    )
    for q in (
        "gravity and friction",
        "gravity on Jupiter",
        "gravity in 1961",
        "not gravity",
        "who discovered gravity",
        "gravity vs friction",
        "What is a quasar?",
    ):
        assert (
            respond_medium(samples, q, [], 0, matcher=matcher)[0].source
            == "clarification"
        )
    matcher["min_gap"] = 4
    assert (
        respond_medium(samples, prompt, [], 0, matcher=matcher)[0].source
        == "clarification"
    )
    assert (
        respond_medium(samples, "gravity", [], 0, matcher=matcher)[0].text
        == "Attraction"
    )
