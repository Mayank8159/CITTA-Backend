import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.v2_api import app
from backend.app.v2_artifacts import materialize
from backend.app.v2_hybrid import compute, mood, simulate
from backend.app.v2_lambda import handler


def test_local_artifact_and_region(monkeypatch, tmp_path):
    class FakeBucket:
        calls = 0

        def head_object(self, **kwargs):
            return {"ContentLength": 3}

        def download_fileobj(self, bucket, key, f):
            self.calls += 1
            f.write(b"abc")

    digest = hashlib.sha256(b"abc").hexdigest()
    fake = FakeBucket()
    monkeypatch.setenv("AWS_REGION", "ap-southeast-2")
    for _ in range(2):
        root = materialize("local", "model", digest, tmp_path, fake)
        assert (root / "v2.pt").read_bytes() == b"abc"
    assert fake.calls == 1
    with pytest.raises(ValueError):
        materialize("local", "model", "0" * 64, tmp_path, fake)
    monkeypatch.setenv("AWS_REGION", "invalid")
    with pytest.raises(ValueError):
        materialize("local", "model", digest, tmp_path, fake)


@pytest.mark.parametrize(
    ("q", "expected"),
    [
        ("2+2", "4"),
        ("mean 1,2,3", "2"),
        ("20% of 45", "9"),
        ("solve 3x + 4 = 10", "x = 2"),
        ("probability 4 of 6", "2/3"),
        ("differentiate x^3", "3*x**2"),
        ("integrate x^2", "x**3/3 + C"),
        ("days between 2024-02-28 and 2024-03-01", "2"),
        ("2 km to m", "2000 m"),
        ("false xor true", "True"),
        ("sqrt 9", "3.0"),
        ("python length", "len(items)"),
    ],
)
def test_compute(q, expected):
    assert expected in compute(q)


def test_simulations():
    states = simulate(-1, 1, 0.5, 4)
    assert states[0]["citta"] == 0
    assert states[-1]["vedana"] == "unpleasant" and len(states[-1]) == 13
    assert all(sum(x["anatta"]) == x["citta"] for x in states)
    assert mood("I am very scared!")["style"] == "gentle"
    assert mood("I am not scared")["style"] == "neutral"
    assert mood("I'm happy")["style"] == "upbeat"


def test_user_boundaries(monkeypatch, tmp_path):
    monkeypatch.setenv("CITTA_TOKENS", "one,two")
    monkeypatch.setenv("CITTA_DB", str(tmp_path / "test.sqlite"))
    monkeypatch.setenv("CITTA_V2_INDEX", str(tmp_path / "index"))
    for k in (
        "CITTA_TABLE",
        "CITTA_V2_WIKI",
        "AWS_LAMBDA_FUNCTION_NAME",
        "CITTA_V2_EXPORT",
    ):
        monkeypatch.delenv(k, raising=False)
    c = TestClient(app)

    def ask(q):
        return c.post("/v2/chat", json={"message": q}).json()

    assert c.get("/v2/memory").status_code == 401
    c.headers["Authorization"] = "Bearer one"
    assert c.get("/v2/model").status_code == 503
    assert ask("how tall is the tower?")["source"] == "clarification"
    assert (
        c.post("/v2/compute", json={"message": "__import__('os')"}).status_code == 422
    )
    assert c.post(
        "/v2/documents",
        json={
            "title": "Optics",
            "body": "A prism separates light into colors.",
            "consent": True,
        },
    ).is_success
    assert ask("prism light")["citation"]["title"] == "Optics"
    assert (
        c.post(
            "/v2/memory", json={"message": "favorite book", "consent": False}
        ).status_code
        == 422
    )
    note = c.post(
        "/v2/memory", json={"message": "favorite book", "consent": True}
    ).json()
    c.headers["Authorization"] = "Bearer two"
    assert c.get("/v2/memory").json() == []
    assert ask("prism light")["source"] == "clarification"
    c.headers["Authorization"] = "Bearer one"
    assert c.delete("/v2/memory/" + note["id"]).is_success
    assert c.delete("/v2/documents", params={"title": "Optics"}).is_success
    assert ask("prism light")["source"] == "clarification"
    assert ask("2+2")["source"] == "calculator"
    assert c.post("/v2/simulate", json={"signal": 1.5}).status_code == 422
    assert c.post("/v2/simulate", json={"signal": 1}).json()[0]["citta"] == 0.35


def test_lambda():
    event = json.loads(Path("infrastructure/event.json").read_text())
    event["rawPath"] = event["requestContext"]["http"]["path"] = "/health"
    assert handler(event, None)["statusCode"] == 200
