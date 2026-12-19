import pytest
from fastapi.testclient import TestClient

from backend.app import inference
from backend.app.main import app
from backend.app.relevance import route
from training.dialogues import dialogues
from training.episodes import episodes
from training.relevance import fit
from training.relevance_data import examples, probes


@pytest.fixture(scope="module")
def router():
    return fit(examples())


def test_unique_splits():
    train = {q for q, _ in examples()}
    assert len(train) == 420
    existing = {r["q"] for r in dialogues() if r["split"] == "train"}
    existing.update(t["q"] for e in episodes("train") for t in e["turns"])
    for split in ("validation", "test"):
        held = {q for q, _ in probes(split)}
        assert len(held) == 30 and not held & (train | existing)
        existing.update(held)
        assert not train & {r["q"] for r in dialogues() if r["split"] == split}
        assert not train & {t["q"] for e in episodes(split) for t in e["turns"]}


def test_routing(router):
    assert route(router, "telescope orbit quartz")[1]["decision"] == "unsupported"
    assert route(router, "Please do it!")[1]["decision"] == "clarification"
    assert route(router, "Explain memory")[1]["intent"] == "memory"
    assert route(router, "")[1]["intent"] == "clarify"


def test_api_route_and_calculator(router, monkeypatch, tmp_path):
    model, _, meta = inference.base_engine()
    # The test installs a legacy router that has no Medium matcher.
    monkeypatch.delitem(meta, "generation", raising=False)
    monkeypatch.setattr(model, "router", router)
    monkeypatch.setenv("CITTA_TOKENS", "local-test")
    monkeypatch.setenv("CITTA_DB", str(tmp_path / "db"))
    monkeypatch.delenv("CITTA_TABLE", raising=False)
    with TestClient(app, headers={"Authorization": "Bearer local-test"}) as client:
        sid = client.post("/sessions").json()["id"]

        def send(q, step):
            return (
                client.post(
                    "/chat",
                    json=dict(session_id=sid, message=q, previous_state={"step": step}),
                )
                .raise_for_status()
                .json()
            )

        query = "Explain memory!"
        reply = send(query, 0)
        assert reply["routing"]["intent"] == "memory"
        assert (
            reply["user_emotion"]
            == client.post("/emotions/predict", json={"message": query}).json()
        )
        math = send("14+8", 1)
        assert math["source"] == "calculator" and math["routing"] is None
        assert "router" not in client.get("/ready").json()


def test_topic_change_and_unrelated_senses(router):
    for prompt in (
        "On another subject, explain attention",
        "New topic: attention",
        "Could we discuss attention?",
    ):
        assert route(router, prompt)[1] == dict(intent="attention", decision="matched")
    for prompt in (
        "my laptop memory",
        "my privacy passcode",
        "changing topics, explain parking tokens",
    ):
        assert route(router, prompt)[1]["decision"] == "unsupported"


def test_previous_distinct_topic(router):
    def turn(intent):
        return dict(session_id="local", kind="episodic", intent=intent)

    question = "Could we return to the previous subject?"
    current = [turn("followup"), turn("code"), turn("code")]
    for records in ([], current, [*current, turn(None), turn("memory")]):
        assert route(router, question, records)[1]["decision"] == "clarification"
    prior = [*current, dict(kind="semantic", intent="affect"), turn("memory")]
    prompt, result = route(router, question, prior)
    assert prompt == router["anchors"]["memory"]
    assert result == dict(intent="memory", decision="context")


def test_previous_topic_session_isolation(router, monkeypatch, tmp_path):
    model, _, meta = inference.base_engine()
    # The test installs a legacy router that has no Medium matcher.
    monkeypatch.delitem(meta, "generation", raising=False)
    monkeypatch.setattr(model, "router", router)
    monkeypatch.setenv("CITTA_TOKENS", "local-test")
    monkeypatch.setenv("CITTA_DB", str(tmp_path / "db"))
    monkeypatch.delenv("CITTA_TABLE", raising=False)
    with TestClient(app, headers={"Authorization": "Bearer local-test"}) as client:
        a, b = [
            client.post("/sessions").raise_for_status().json()["id"] for _ in range(2)
        ]

        def send(sid, step, message):
            body = dict(session_id=sid, message=message, previous_state={"step": step})
            return client.post("/chat", json=body).raise_for_status().json()["routing"]

        send(a, 0, "explain memory")
        send(a, 1, "explain attention")
        q = "go back to the previous topic"
        assert send(b, 0, q)["decision"] == "clarification"
        assert send(a, 2, q) == dict(intent="memory", decision="context")
        assert send(a, 3, q)["intent"] == "attention"
        client.delete("/memory").raise_for_status()
        assert send(a, 4, q)["decision"] == "clarification"


def test_expanded_data_separation():
    from backend.app.relevance import words
    from training.episodes import extra_training
    from training.relevance_data import expanded_examples
    from training.semantic_cases import holdout, semantic_cases

    training = {q for q, _ in expanded_examples()}
    assert len(training) == 492
    # The development suite reuses familiar setup questions.
    held = {
        q
        for case in semantic_cases()
        for phase, q, _ in case
        if phase not in ("opening", "switch")
    }
    held.update(q for case in holdout() for _, q, _ in case)
    held.update(q for split in ("validation", "test") for q, _ in probes(split))
    assert not training & held
    training.update(r["q"] for r in dialogues() if r["split"] == "train")
    training.update(
        t["q"] for row in [*episodes("train"), *extra_training()] for t in row["turns"]
    )
    normalized = {tuple(words(q)) for q in training}
    assert not normalized.intersection(
        tuple(words(q)) for case in holdout() for _, q, _ in case
    )


def test_choice_and_recap_in_sessions(router, monkeypatch, tmp_path):
    model, _, meta = inference.base_engine()
    # The test installs a legacy router that has no Medium matcher.
    monkeypatch.delitem(meta, "generation", raising=False)
    monkeypatch.setattr(model, "router", router)
    monkeypatch.setenv("CITTA_TOKENS", "local-test")
    monkeypatch.setenv("CITTA_DB", str(tmp_path / "db"))
    monkeypatch.delenv("CITTA_TABLE", raising=False)
    with TestClient(app, headers={"Authorization": "Bearer local-test"}) as client:
        a, b = [
            client.post("/sessions").raise_for_status().json()["id"] for _ in range(2)
        ]

        def send(sid, step, message):
            body = dict(session_id=sid, message=message, previous_state={"step": step})
            return client.post("/chat", json=body).raise_for_status().json()

        ask = send(a, 0, "Describe memory or attention")
        assert ask["source"] == "clarification"
        assert ask["routing"]["choices"] == ["memory", "attention"]
        assert send(b, 0, "the latter")["source"] == "clarification"
        assert send(a, 1, "the latter")["routing"]["intent"] == "attention"
        assert send(a, 2, "explain tokens")["routing"]["intent"] == "token"
        recap = send(a, 3, "what were we discussing before this?")
        assert recap["source"] == "recap" and "attention" in recap["response"]
        assert send(a, 4, "yes please")["routing"] == dict(
            intent="attention", decision="context"
        )
        assert send(a, 5, "the first option")["source"] == "clarification"
        send(b, 1, "memory or privacy")
        send(b, 2, "6 + 1")
        assert send(b, 3, "the former")["source"] == "clarification"


def test_refs_are_bounded(router):
    from backend.app.references import resolve

    for prompt in (
        "Would you describe focus or attention please?",
        "Explain privacy or study tips please",
    ):
        assert resolve(router, prompt, [])[2].source == "clarification"
    for prompt in (
        "buy a subway token or memory stick",
        "first aid",
        "what were we discussing about pizza",
        "explain memory or memory",
    ):
        assert resolve(router, prompt, []) is None
    assert (
        resolve(
            router, "the first one", [dict(kind="semantic", choices=["code", "memory"])]
        )[2].source
        == "clarification"
    )


def test_natural_followup_boundaries(router, monkeypatch, tmp_path):
    from backend.app.followups import detail_request

    assert detail_request("Could you give a practical illustration?")
    for message in (
        "tell me more about privacy",
        "give an example of tokenization",
        "please help",
        "show my saved notes",
    ):
        assert not detail_request(message)

    model, _, meta = inference.base_engine()
    # The test installs a legacy router that has no Medium matcher.
    monkeypatch.delitem(meta, "generation", raising=False)
    monkeypatch.setattr(model, "router", dict(router, natural_followups=True))
    monkeypatch.setenv("CITTA_TOKENS", "demo-local")
    monkeypatch.setenv("CITTA_DB", str(tmp_path / "db"))
    monkeypatch.delenv("CITTA_TABLE", raising=False)
    with TestClient(app, headers={"Authorization": "Bearer demo-local"}) as client:
        a, b = [
            client.post("/sessions").raise_for_status().json()["id"] for _ in range(2)
        ]

        def send(sid, step, message):
            data = dict(session_id=sid, previous_state={"step": step}, message=message)
            return client.post("/chat", json=data).raise_for_status().json()

        prompt = "Could you give a practical illustration?"
        send(a, 0, "explain attention")
        assert send(b, 0, prompt)["source"] == "clarification"
        assert send(a, 1, prompt)["routing"]["intent"] == "followup"
        assert (
            send(a, 2, "tell me more about privacy")["routing"]["intent"] == "privacy"
        )
        send(a, 3, "5 * 3")
        assert send(a, 4, prompt)["source"] == "clarification"
        send(a, 5, "explain tokens")
        client.delete("/memory").raise_for_status()
        assert send(a, 6, prompt)["source"] == "clarification"


def test_conversational_classifier():
    from backend.app.followups import detail_request
    from backend.app.relevance import words
    from training.natural_data import natural_examples

    rows = natural_examples()
    assert len(rows) == len({tuple(words(q)) for q, _ in rows}) == 642
    model = fit(rows)
    model["natural_followups"] = True
    for q in (
        "where can i study abroad",
        "my schedule for the bus",
        "what token opens a locker",
        "how to play a board game with a token",
    ):
        assert route(model, q)[1]["decision"] != "matched"
    for q, topic in (
        ("what is the role of memory", "memory"),
        ("where can i begin with a coding error", "code"),
    ):
        assert route(model, q)[1]["intent"] == topic
    for q in (
        "can you flesh this out",
        "please break it down",
        "what is an everyday example",
    ):
        assert detail_request(q)
