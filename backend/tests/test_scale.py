from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import torch

from backend.app import batching
from backend.app.calculator import calculate, stored_result
from backend.app.model import MindMomentEngine
from backend.app.relevance import words
from backend.app.trace import trace
from training.breadth_data import breadth_examples
from training.programming import examples
from training.reason_cases import CONTROLS, FRESH, FRESH_CONTROLS
from training.reason_cases import QUESTIONS as EARLIER
from training.scale_cases import OUTSIDE, QUESTIONS
from training.scale_data import additions
from training.scale_eval import BRANCHES, MATH


def test_scale_data_is_separate():
    def normalized(lines):
        return {tuple(words(q)) for q in lines}

    prior = normalized(q for q, _ in breadth_examples() + list(examples()))
    extra = normalized(q for q, _ in additions())
    earlier = normalized([q for q, _, _ in EARLIER + FRESH] + CONTROLS + FRESH_CONTROLS)
    held = normalized([q for q, _ in QUESTIONS] + OUTSIDE)
    assert len(held) == 18 and not held & (prior | extra | earlier)
    assert len(extra) == 44 and not extra & (prior | earlier)


@pytest.mark.parametrize("case", MATH)
def test_exact_multistep(case):
    records = []
    for i, (prompt, target) in enumerate(case):
        result = calculate(prompt, records, i, advanced=True)
        assert result is not None
        value = stored_result(dict(source="calculator", response=result))
        assert value == target
        records.insert(
            0, dict(session_id="s", kind="episodic", step=i + 1, calculation=value)
        )


def test_no_invalid_result_reuse():
    assert calculate("solve 2x + 1 = 8") is None
    assert calculate("solve 0x+5=6", advanced=True).startswith("No value")
    assert calculate("0x+1=1", advanced=True).startswith("Every value")
    assert calculate("x*x=4", advanced=True) is None
    assert calculate("20% of 100 apples", advanced=True) is None
    assert "starting number" in calculate(
        "increase that by 25%",
        [dict(session_id="s", kind="episodic", step=2, calculation="5")],
        4,
        advanced=True,
    )


@pytest.mark.parametrize("code,expected", BRANCHES)
def test_conditional_trace(code, expected):
    message = "Trace: " + code
    assert trace(message).source == "clarification"
    result = trace(message, branches=True)
    assert result.source == "trace" and result.text.endswith("Output\n" + expected)


def test_reject_unbounded_conditions():
    for code in (
        "if input(): print(2)",
        "if 1 < 2 < 3: print(2)",
        "if 1==1: print(open('file'))",
    ):
        assert trace("Trace: " + code, branches=True).source == "clarification"


@torch.inference_mode()
def test_batched_token_equality():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(30)
        model = MindMomentEngine(profile="small", encoded_prompt=True).eval()
        states = [torch.randn(1, 128) for _ in range(4)]
        reference = [model.generate([4], c, 128, reuse_prefix=True) for c in states]
        assert batching.greedy(model, states, 128) == reference
        assert batching.greedy(model, states[::-1], 128) == reference[::-1]


def test_queued_failure_wakes_waiters_and_allows_retry(monkeypatch):
    entered = Event()
    release = Event()
    calls = []

    def fake(model, rows, vocab):
        calls.append(rows)
        if len(calls) == 1:
            entered.set()
            assert release.wait(10)
        if len(calls) == 2:
            raise ValueError("test failure")
        return rows

    monkeypatch.setattr(batching, "greedy", fake)
    pending = batching.PendingDecodes(None, 128)
    with ThreadPoolExecutor(5) as pool:
        first = pool.submit(pending.submit, 0)
        assert entered.wait(10)
        others = [pool.submit(pending.submit, i) for i in range(1, 5)]
        with pending.ready:
            assert pending.ready.wait_for(lambda: len(pending.queue) == 4, timeout=5)
        release.set()
        assert first.result(timeout=10) == 0
        for future in others:
            with pytest.raises(ValueError, match="test failure"):
                future.result(timeout=10)
    assert pending.submit(7) == 7


def test_repeat_instructions_falls_back_to_loop_router(monkeypatch):
    from backend.app import lessons

    router = dict(
        advanced=True,
        lessons={},
        anchors={},
        questions={},
        cards={"repeat_call": ("function", "yes", "example")},
    )
    monkeypatch.setattr(
        lessons, "route", lambda *_: ("repeat_call", {"decision": "matched"})
    )
    assert (
        lessons.lesson_turn(
            router, "How can I repeat instructions in a program?", [], 0
        )
        is None
    )
