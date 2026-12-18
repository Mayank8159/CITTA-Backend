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
    model, _, _ = inference.load()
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
