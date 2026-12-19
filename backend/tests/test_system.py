import json
import sys
from pathlib import Path

import pytest
import torch
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.app.inference import load, root
from backend.app.lambda_handler import handler
from backend.app.main import app
from backend.app.model import MindMomentEngine, keys
from backend.app.storage import Document
from training.cli import data, main, tokenizer


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CITTA_TOKENS", "alpha,beta")
    monkeypatch.delenv("CITTA_TABLE", raising=False)
    monkeypatch.setenv("CITTA_DB", str(tmp_path / "db"))
    return TestClient(app, headers={"Authorization": "Bearer alpha"})


def test_storage(client):
    a, b = Document("same"), Document("same")
    a.save()
    with pytest.raises(HTTPException):
        b.save()
    assert TestClient(app).get("/sessions").status_code == 401
    assert client.post("/chat", json={}).status_code == 422


def test_chat(client):
    id = client.post("/sessions").json()["id"]
    assert (
        client.get(
            "/sessions/" + id, headers={"Authorization": "Bearer beta"}
        ).status_code
        == 404
    )
    req = dict(session_id=id, previous_state={"step": 0}, message="hello")
    reply = client.post("/chat", json=req).json()
    assert reply["response"] and reply["model_version"] != "frontend-mock"
    assert (
        set(
            [
                "response_id",
                "transition_id",
                "response",
                "user_emotion",
                "state",
                "action",
                "model_version",
                "transition",
            ]
        )
        <= reply.keys()
    )
    assert sum(reply["policy"].values()) == pytest.approx(1)
    assert client.post("/chat", json=req).status_code == 409
    req["variant"] = 1
    alt = client.post("/chat/regenerate", json=req).json()
    assert alt["transition_id"] == 1
    for item in (reply, alt):
        assert set(item["response_emotion"]) == set(keys)
        assert set(item["response_emotion_levels"]) == set(keys)
        for key, value in item["response_emotion"].items():
            assert 0 <= value <= 1
            assert item["response_emotion_levels"][key] == (
                "high" if value >= 0.7 else "moderate" if value >= 0.35 else "low"
            )
    stored = client.get("/sessions/" + id).json()["turns"][-1]["reply"]
    assert stored["response_emotion"] == alt["response_emotion"]
    assert stored["response_emotion_levels"] == alt["response_emotion_levels"]
    for rating in ["up", "down"]:
        assert client.post(
            "/feedback",
            json=dict(session_id=id, response_id=alt["response_id"], rating=rating),
        ).is_success
    assert len(client.get("/feedback").json()) == 1
    assert (
        client.post(
            "/chat",
            json=dict(req, previous_state={"step": 1}, variant=0, message="thanks"),
        ).json()["transition_id"]
        == 2
    )
    assert len(client.get("/sessions/" + id + "/trace").json()) == 2
    assert client.delete("/sessions/" + id).is_success
    assert not client.get("/memory").json()


def test_labs(client):
    for _ in range(2):
        rows = client.post(
            "/cognition/simulate", json={"steps": 60, "stimulus": "failure"}
        ).json()
    assert len(rows) == 60 and rows[-1]["id"] == 120
    assert all(0 <= v <= 1 for v in rows[-1]["current"]["affect"].values())
    assert (
        client.post("/emotions/update", json={"stimulus": {"joy": 2}}).status_code
        == 422
    )
    assert len(client.post("/emotions/predict", json={"message": "hello"}).json()) == 6
    assert sum(
        client.post("/rl/simulate", json={}).json()[-1]["distribution"].values()
    ) == pytest.approx(1)
    for s in ["orange", "apple"]:
        client.post("/memory", json=dict(title=s, description=s))
    item = client.post("/memory/search", json={"message": "orange"}).json()[0]
    assert item["title"] == "orange"
    assert len(client.delete("/memory/" + item["id"]).json()) == 1


@pytest.mark.parametrize("cell", ["GRU", "RNN", "LSTM"])
def test_model(cell):
    model = MindMomentEngine(cell=cell).eval()
    h = torch.zeros(1, 128)
    x = torch.tensor([[1, 7, 8]])
    c, *_ = model.moment(x, x, torch.zeros(1, 6), (h, h) if cell == "LSTM" else h)
    logits = model(x, c)
    assert torch.allclose(logits[:, :2], model(torch.tensor([[1, 7, 9]]), c)[:, :2])
    assert not torch.allclose(logits, model(x, c * 0))
    logits.mean().backward()
    assert model.cell.weight_ih.grad is not None


def test_tokenizer():
    t = tokenizer(data(), 1024)
    assert t.decode(t.encode("चित्त 🌱").ids) == "चित्त 🌱"
    assert len({r["q"] for r in data()}) == len(data())
    assert load()[2]["tokenizer"]


def test_resume(tmp_path, monkeypatch):
    for folder, n, resume in [("a", 2, False), ("b", 1, False), ("b", 2, True)]:
        monkeypatch.setattr(
            sys,
            "argv",
            ["cli", "joint", "--root", str(tmp_path / folder), "--steps", str(n)]
            + (["--resume"] if resume else []),
        )
        main()
    a, b = [
        torch.load(p, weights_only=True)["weights"] for p in tmp_path.rglob("joint.pt")
    ]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_checkpoint_selection(tmp_path, monkeypatch):
    args = ["cli", "joint", "--root", str(tmp_path), "--patience", "2"]
    for options in [["--steps", "75"], ["--steps", "150", "--resume"]]:
        monkeypatch.setattr(sys, "argv", args + options)
        main()
    folder = tmp_path / "nano/D/GRU/17"
    latest = torch.load(folder / "joint.pt", weights_only=True)
    best = torch.load(folder / "joint.best.pt", weights_only=True)
    assert latest["selection"] == (best["metrics"]["loss"], 2)
    assert best["step"] < latest["step"] < 150


def test_lambda():
    assert (
        handler(json.loads(Path("infrastructure/event.json").read_text()), None)[
            "statusCode"
        ]
        == 200
    )
    assert root.exists()


def test_single_initialization_and_version_boundary(client, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from unittest.mock import patch

    from backend.app import inference, main

    inference.load.cache_clear()
    barrier = Barrier(4, timeout=30)

    def get_model(_):
        barrier.wait()
        return inference.load()[0]

    with (
        patch.object(inference.torch, "load", wraps=torch.load) as loader,
        ThreadPoolExecutor(4) as pool,
    ):
        models = list(pool.map(get_model, range(4)))
        assert loader.call_count == 1
        assert all(m is models[0] for m in models)
    sid = client.post("/sessions").json()["id"]
    req = dict(session_id=sid, message="2 + 3", previous_state={"step": 0})
    old = client.post("/chat", json=req).raise_for_status().json()
    monkeypatch.setitem(inference.load()[2], "version", "other-export")
    assert client.post("/chat/regenerate", json=dict(req, variant=1)).status_code == 409
    assert client.post("/chat", json=req).status_code == 409
    req["previous_state"]["step"] = 1
    with patch.object(main, "respond", wraps=inference.respond) as spy:
        reply = client.post("/chat", json=req).raise_for_status().json()
        assert not spy.call_args.args[2]
        assert reply["transition_id"] == 2
    assert client.get("/sessions/" + sid).json()["turns"][0]["reply"] == old
