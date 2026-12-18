import pytest
from fastapi.testclient import TestClient

from backend.app.calculator import calculate
from backend.app.inference import load
from backend.app.knowledge import NASA, PLANETS, WIND, facts, recall
from backend.app.main import app
from infrastructure.verify_endpoint import verify


def test_verifier_local_only(tmp_path, monkeypatch):
    monkeypatch.setenv("CITTA_TOKENS", "local-verification-token")
    monkeypatch.setenv("CITTA_DB", str(tmp_path / "db"))
    monkeypatch.delenv("CITTA_TABLE", raising=False)
    path = tmp_path / "endpoint.json"
    url = "https://localtest.execute-api.ap-southeast-2.amazonaws.com"
    with TestClient(app) as client:
        with pytest.raises(RuntimeError):
            verify(
                client, url, "ap-southeast-2", "wrong", "local-verification-token", path
            )
        assert not path.exists()
        verify(
            client,
            url,
            "ap-southeast-2",
            load()[2]["version"],
            "local-verification-token",
            path,
            extended=True,
        )
        assert (
            url in path.read_text()
            and "local-verification-token" not in path.read_text()
        )
        assert not client.get(
            "/sessions", headers={"Authorization": "Bearer local-verification-token"}
        ).json()


@pytest.mark.parametrize(
    "q,a",
    [
        ("what is 3 + 4 * 5?", "23"),
        ("calculate (3 + 4) * 5", "35"),
        ("7 / 2", "7/2"),
        ("8/2/2", "2"),
        ("0.1 + 0.2", "3/10"),
        ("-2 × (-3 + 1)", "4"),
        ("4 / (2-2)", "Division by zero is undefined."),
    ],
)
def test_arithmetic(q, a):
    assert calculate(q) == "Calculator · " + a


def test_boundaries():
    for q in ["__import__('os')", "print(1+2)", "2+2 apples", "1+" * 100]:
        assert calculate(q) is None
    for q in ["2**50", "4//2", "2 + 1 2", "3*(4", "1234567890+1"]:
        assert "Check" in calculate(q)


def test_order():
    for i, name in enumerate(PLANETS):
        for direction, delta in [("before", -1), ("after", 1)]:
            hit = facts(f"Which planet comes {direction} {name}?", [])
            assert hit.reference == NASA
            if 0 <= i + delta < 8:
                assert hit.subject == PLANETS[i + delta]
            else:
                assert hit.text.startswith("No planet")
    assert facts("What is solar wind?", []).reference == WIND
    assert facts("What is the weather on Mars?", []) is None
    assert facts("What is Earth made of?", []) is None
    assert facts("Which planet is after it?", []).source == "clarification"


def test_ambiguity():
    notes = [
        dict(
            id=str(i),
            kind="semantic",
            title="project date",
            description="Friday",
            tags=[],
        )
        for i in range(2)
    ]
    assert recall("recall project date", notes).source == "clarification"
    assert recall("recall appointment", notes).reference is None
    assert recall("recall project date", notes[:1]).reference == "0"


def test_api(tmp_path, monkeypatch):
    monkeypatch.setenv("CITTA_TOKENS", "a,b")
    monkeypatch.setenv("CITTA_DB", str(tmp_path / "local.sqlite"))
    monkeypatch.delenv("CITTA_TABLE", raising=False)
    with TestClient(app, headers={"Authorization": "Bearer a"}) as client:

        def new():
            return client.post("/sessions").raise_for_status().json()["id"]

        def send(sid, q, i):
            return (
                client.post(
                    "/chat",
                    json=dict(session_id=sid, message=q, previous_state={"step": i}),
                )
                .raise_for_status()
                .json()
            )

        a = new()
        b = new()
        assert (
            send(a, "What is the fourth planet from the Sun?", 0)["subject"] == "Mars"
        )
        assert send(b, "Which planet comes after it?", 0)["source"] == "clarification"
        assert send(a, "Which planet comes after it?", 1)["subject"] == "Jupiter"
        assert send(a, "Which planet comes after it?", 2)["subject"] == "Saturn"
        n = client.post(
            "/memory",
            json=dict(title="Orchid meeting", tags=["venue"], description="Room 43"),
        ).json()
        client.post(
            "/memory", json=dict(title="Another meeting", description="Room 17")
        )
        query = "Orchid appointment location"
        assert (
            client.post("/memory/search", json={"message": query}).json()[0]["id"]
            == n["id"]
        )
        r = send(a, "recall " + query, 3)
        assert (
            r["source"] == "memory"
            and r["reference"] == n["id"]
            and "Room 43" in r["response"]
        )
        client.headers["Authorization"] = "Bearer b"
        assert send(new(), "recall " + query, 0)["reference"] is None
        client.headers["Authorization"] = "Bearer a"
        assert client.delete("/memory/" + n["id"]).is_success
        assert send(a, "recall " + query, 4)["reference"] is None
