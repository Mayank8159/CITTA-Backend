from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from backend.app.v3_api import app, limits
from backend.app.v3_generation import generate
from backend.app.v3_inference import network
from backend.app.v3_retrieval import index_path, search


@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setenv("CITTA_V3_TOKEN", "t" * 48)
    monkeypatch.delenv("CITTA_V3_EXPORT", raising=False)
    monkeypatch.setenv("CITTA_V3_DB", str(tmp_path / "session.sqlite"))
    network.cache_clear()
    limits.clear()
    with TestClient(app) as client:
        assert client.get("/v3/model").status_code == 401
        client.headers.update(
            {"Authorization": "Bearer " + "t" * 48, "X-Citta-Client": "a" * 64}
        )
        yield client
    limits.clear()
    network.cache_clear()


def test_modes(api):
    assert api.get("/v3/ready").json()["modes"] == ["hybrid"]
    assert api.get("/v3/model").status_code == 503
    assert (
        api.get("/v3/sessions", headers={"Origin": "https://example.com"}).status_code
        == 403
    )
    assert api.post("/v3/sessions", json={"key": "z" * 17500}).status_code == 413
    key = api.post("/v3/sessions", json={}).json()["id"]
    payload = dict(session_id=key, message="How are you?")
    assert api.post("/v3/chat", json={**payload, "mode": "neural"}).status_code == 503
    assert api.post("/v3/complete", json=payload).status_code == 503
    assert api.post("/v3/chat", json={**payload, "top_p": 2}).status_code == 422
    assert api.post("/v3/chat", json={**payload, "message": " "}).status_code == 422
    assert api.post("/v3/chat", json=payload).json()["source"] == "unavailable"


def test_sessions(api):
    key = api.post("/v3/sessions", json={}).json()["id"]
    link = "/v3/sessions/" + key
    for message, answer in (
        ("What is 25 multiplied by 16?", "400"),
        ("20% of 45", "9"),
    ):
        out = api.post("/v3/chat", json=dict(session_id=key, message=message)).json()
        assert out["response"] == answer and out["source"] == "calculator"
        assert "confidence" not in out and not out["citations"]
    payload = dict(session_id=key, response_id=out["response_id"])
    assert api.post("/v3/feedback", json=dict(**payload, rating=1)).status_code == 200
    assert api.post("/v3/regenerate", json=payload).status_code == 200
    assert api.post("/v3/regenerate", json=payload).status_code == 409
    assert len(api.get(link).json()["turns"]) == 2
    api.headers["X-Citta-Client"] = "b" * 64
    assert api.get(link).status_code == api.delete(link).status_code == 404
    assert not api.get("/v3/sessions").json()
    api.headers["X-Citta-Client"] = "a" * 64
    assert api.delete(link).status_code == 200
    assert api.get(link).status_code == 404


@pytest.mark.skipif(not index_path().exists(), reason="Private index")
def test_evidence(api):
    key = api.post("/v3/sessions", json={}).json()["id"]
    for message, expected in (
        ("I'm happy!", ""),
        ("what is imperamance", "everything changes"),
        ("who was buddha", "Siddhartha Gautama"),
        ("tell me more", ""),
        ("who was Ashoka", "emperor"),
    ):
        result = api.post(
            "/v3/chat", json={"session_id": key, "message": message}
        ).json()
        if expected or message == "tell me more":
            assert result["source"] == "retrieval"
            assert expected in result["response"]
            assert result["citations"][0]["url"].startswith(
                "https://simple.wikipedia.org/"
            )
    assert search("what is impermanence")[0]["matched_term"] == "impermanence"
    assert not search("current news today")


class Model(torch.nn.Module):
    def __init__(self, sequence):
        super().__init__()
        self.config = SimpleNamespace(context=8)
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.sequence = iter(sequence)

    def forward(self, ids, cache):
        scores = torch.zeros(1, 1, 8)
        scores[0, 0, next(self.sequence)] = 100.0
        return scores, None


class Tokenizer:
    def get_vocab_size(self):
        return 8

    def decode(self, x):
        return "".join({4: "A", 5: "B", 6: "<|user|>", 7: "C"}[n] for n in x)

    def encode(self, s):
        return SimpleNamespace(ids=list(s))


def test_stopping():
    for seq, reason, text in (
        ([4, 2], "eos", "A"),
        ([4, 5, 6], "turn", "AB"),
        ([4, 4, 4], "repetition", "A"),
    ):
        result = generate(Model(seq), Tokenizer(), [1], temperature=0)
        assert (result["stop"], result["text"]) == (reason, text)
    assert generate(Model([4]), Tokenizer(), [1] * 7)["text"] == "A"
    with pytest.raises(ValueError):
        generate(Model([]), Tokenizer(), [1] * 8)


def test_rate_limit(api):
    for _ in range(90):
        assert api.get("/v3/config").status_code == 200
    assert api.get("/v3/config").status_code == 429
