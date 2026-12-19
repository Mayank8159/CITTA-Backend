import pytest
import torch

from backend.app.lessons import range_context
from backend.app.model import MindMomentEngine
from backend.app.relevance import words
from backend.app.trace import trace
from training.breadth_data import breadth_examples
from training.programming import examples
from training.reason_cases import CONTROLS, FRESH, FRESH_CONTROLS, QUESTIONS


def test_questions_are_separate():
    seen = {tuple(words(q)) for q, _ in [*breadth_examples(), *examples()]}
    prompts = [q for q, _, _ in QUESTIONS + FRESH] + CONTROLS + FRESH_CONTROLS
    assert len({tuple(words(q)) for q in prompts}) == len(prompts)
    assert not seen.intersection(tuple(words(q)) for q in prompts)


@torch.inference_mode()
def test_prefix_logits_and_reset():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        model = MindMomentEngine(profile="small").eval()
        c = torch.randn(1, 128)
        seq = torch.randint(5, 512, (1, 17))
        cache = {}
        for n in range(3, 18):
            prefix = seq[:, :n]
            start = 0 if n == 3 else n - 1
            cached = model.last_logits(prefix[:, start:], c, 512, cache, start)
            torch.testing.assert_close(
                cached, model.last_logits(prefix, c, 512), atol=2e-5, rtol=2e-5
            )
        model.limit = 6
        for temperature in (0, 0.85):

            def generate(enabled):
                return model.generate(
                    [1, 5, 4],
                    c,
                    512,
                    length=16,
                    temperature=temperature,
                    reuse_prefix=enabled,
                )

            assert generate(False) == generate(True) == generate(True)


@pytest.mark.parametrize(
    "snippet",
    [
        "import os",
        "print(open('file'))",
        "print(x)",
        "print(True)",
        "while True: pass",
        "print(10 ** 12)",
        "print(1000000000 * 2)",
        "for n in range(21): print(n)",
        "print = 3",
        "x = 2.3",
        "for n in range(2):\n    for j in range(2): print(j)",
        "for i in range(20):\n    n = i\n    print(n)",
        "print(1)\nprint(unknown)",
        "print(1); raise Exception",
    ],
)
def test_trace_rejects_unsupported_or_excessive_input(snippet):
    assert trace("Trace: " + snippet).source == "clarification"


def test_trace_is_local_and_bounded():
    assert trace("print(10)") is None
    reply = trace("Trace Python:\nx = 1\nfor n in range(1,5): x *= n\nprint(x)")
    assert reply.text.endswith("Output\n24")
    assert trace("Trace: print(x)").source == "clarification"
    assert "zero" in trace("Trace: print(1 // 0)").text


def test_range_requires_a_programming_cue():
    assert not range_context("What is the range of a vehicle?")
    assert range_context("How does range(3) work?")
    assert range_context("Is the range stop included?")


def test_trace_handles_indentation():
    for code in ("Trace: n=3\nprint(n)", "Trace:\n  n=3\n  print(n)"):
        assert trace(code).text.endswith("Output\n3")
