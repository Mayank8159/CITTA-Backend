from fastapi.testclient import TestClient

from backend.app import inference
from backend.app.calculator import calculate, stored_result
from backend.app.followups import followup_prompt
from backend.app.main import app
from training.diversity import sequences
from training.relevance import fit
from training.relevance_data import examples


def test_ordered_math_and_bounds():
    answer = calculate("Start with twelve, add three, then multiply by two")
    assert answer.splitlines()[:2] == ["12 + 3 = 15", "15 * 2 = 30"]
    assert stored_result(dict(source="calculator", response=answer)) == "30"
    assert stored_result(dict(source="decoder", response=answer)) is None
    assert calculate("start with 1 then divide by zero").endswith("undefined.")
    assert calculate("start with 10, add 2 apples") is None
    assert calculate("start with 1" + ", add 1" * 7) is None
    assert calculate("start with 999999999" + ", multiply by 999999999" * 4).endswith(
        "smaller numbers."
    )
    assert calculate("start with -0.5 then multiply by -3").endswith("3/2")


def test_example_splits_and_cues():
    groups = set()
    for split, n in [("train", 108), ("validation", 12), ("test", 12)]:
        rows = list(sequences(split))
        assert len(rows) == n
        for row in rows:
            assert row["group"] not in groups
            groups.add(row["group"])
            assert len({t["a"] for t in row["turns"][2:]}) == 3
    router = {"anchors": {"memory": "explain memory"}}
    records = [dict(kind="episodic", session_id="a", intent="memory")]
    for prefix in ("example", "another", "more"):
        prompt, exhausted = followup_prompt(router, {"memory"}, records)
        assert prompt == prefix + " explain memory" and not exhausted
        records.insert(0, dict(kind="episodic", session_id="a", intent="followup"))
    assert followup_prompt(router, {"memory"}, records) == (None, True)


def test_session_arithmetic_and_examples(tmp_path, monkeypatch):
    monkeypatch.setenv("CITTA_TOKENS", "local-test")
    monkeypatch.setenv("CITTA_DB", str(tmp_path / "test.sqlite"))
    monkeypatch.delenv("CITTA_TABLE", raising=False)
    model, _, meta = inference.base_engine()
    # The test installs a legacy router that has no Medium matcher.
    monkeypatch.delitem(meta, "generation", raising=False)
    monkeypatch.setattr(model, "router", fit(examples()))
    monkeypatch.setitem(meta, "example_topics", ["memory"])
    monkeypatch.setitem(meta, "focused", True)
    with TestClient(app, headers={"Authorization": "Bearer local-test"}) as c:
        a, b = [c.post("/sessions").raise_for_status().json()["id"] for _ in range(2)]

        def send(sid, step, q):
            body = dict(session_id=sid, previous_state={"step": step}, message=q)
            return c.post("/chat", json=body).raise_for_status().json()

        assert send(a, 0, "1 / 3")["response"].endswith("1/3")
        assert "starting number" in send(b, 0, "multiply that by 3")["response"]
        assert send(a, 1, "multiply that by 3")["response"].endswith(" 1")
        latest = next(r for r in c.get("/memory").json() if r["session_id"] == a)
        c.delete("/memory/" + latest["id"]).raise_for_status()
        assert "starting number" in send(a, 2, "multiply that by 3")["response"]
        send(a, 3, "explain memory")
        for step in range(4, 7):
            assert send(a, step, "give me another example")["source"] == "decoder"
        assert send(a, 7, "give me another example")["source"] == "clarification"
