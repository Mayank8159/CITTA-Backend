import pytest
import torch

from backend.app.followups import detail_request
from backend.app.model import MindMomentEngine, profiles
from backend.app.relevance import words
from training import (
    blind_cases,
    maturity_cases,
    natural_cases,
    paraphrase_cases,
    release_cases,
    reserved_cases,
)
from training.breadth_data import breadth_examples
from training.dialogues import dialogues
from training.diversity import sequences
from training.episodes import episodes, extra_training
from training.general_data import general_examples
from training.meaning_data import meaning_examples
from training.readiness import DIALOGUES, OUTSIDE


@pytest.mark.parametrize("profile", ["nano", "small"])
@torch.inference_mode()
def test_projection_and_decoding(profile):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(97)
        model = MindMomentEngine(profile=profile).eval()
        assert model.fast_greedy == (profile == "small")
        vocab, width, *_ = profiles[profile]
        condition = torch.randn(2, width)
        for length in (1, 7, model.limit):
            tokens = torch.randint(vocab, (2, length))
            expected = model(tokens, condition)[:, -1, : vocab - 13]
            torch.testing.assert_close(
                model.last_logits(tokens, condition, vocab - 13),
                expected,
                atol=2e-5,
                rtol=2e-5,
            )
        for temperature in (0, 0.85):

            def run(fast):
                model.fast_greedy = fast
                return model.generate(
                    [4],
                    condition[:1],
                    vocab - 13,
                    temperature=temperature,
                    seed=7,
                    length=12,
                )

            assert run(False) == run(True)


@pytest.mark.parametrize(
    "dialogues_to_test, outside",
    [
        (DIALOGUES, OUTSIDE),
        (natural_cases.DIALOGUES, natural_cases.OUTSIDE),
        (blind_cases.DIALOGUES, blind_cases.OUTSIDE),
        (reserved_cases.DIALOGUES, reserved_cases.OUTSIDE),
        (paraphrase_cases.DIALOGUES, paraphrase_cases.OUTSIDE),
        (release_cases.DIALOGUES, release_cases.OUTSIDE),
        (maturity_cases.DIALOGUES, maturity_cases.OUTSIDE),
    ],
)
def test_readiness_prompts_are_separate(dialogues_to_test, outside):
    seen = {q for q, _ in breadth_examples()}
    from training.maturity import additions as new_questions

    seen.update(q for q, _ in new_questions())
    if dialogues_to_test in (release_cases.DIALOGUES, maturity_cases.DIALOGUES):
        from training.programming import examples
        from training.scale_data import additions

        seen.update(q for q, _ in examples())
        seen.update(q for q, _ in additions())
    seen.update(r["q"] for r in dialogues() if r["split"] == "train")
    for source in (episodes("train"), extra_training(), sequences("train")):
        seen.update(t["q"] for item in source for t in item["turns"])
    for previous, negatives in [
        (DIALOGUES, OUTSIDE),
        (natural_cases.DIALOGUES, natural_cases.OUTSIDE),
        (blind_cases.DIALOGUES, blind_cases.OUTSIDE),
        (reserved_cases.DIALOGUES, reserved_cases.OUTSIDE),
        (paraphrase_cases.DIALOGUES, paraphrase_cases.OUTSIDE),
        (release_cases.DIALOGUES, release_cases.OUTSIDE),
        (maturity_cases.DIALOGUES, maturity_cases.OUTSIDE),
    ]:
        if previous is dialogues_to_test:
            break
        seen.update(negatives)
        seen.update(q for _, a, b, _, c in previous for q in (a, b, c))
    held = [q for _, a, b, _, c in dialogues_to_test for q in (a, b, c)] + outside

    def normalize(text):
        return tuple(words(text))

    assert len(set(map(normalize, held))) == 48
    assert not set(map(normalize, seen)).intersection(map(normalize, held))


def test_extended_details_require_opt_in_and_no_named_subject():
    for request in ("Please put that in simpler terms", "Can you be more specific?"):
        assert not detail_request(request)
        assert detail_request(request, extended=True)
    for request in (
        "Can you show how a camera works?",
        "Sketch a house",
        "What time is it?",
    ):
        assert not detail_request(request, extended=True)


def test_general_training_additions_are_distinct():
    from training.natural_data import natural_examples

    baseline = natural_examples()
    rows = general_examples()
    assert rows[: len(baseline)] == baseline
    prior = {tuple(words(text)) for text, _ in baseline}
    added = {tuple(words(text)) for text, _ in rows[len(baseline) :]}
    assert len(added) == 129
    assert not prior & added


def test_meaning_training_data():
    old = general_examples()
    rows = meaning_examples()
    assert rows[: len(old)] == old
    added = {tuple(words(q)) for q, _ in rows[len(old) :]}
    assert len(added) == 88
    assert not added.intersection(tuple(words(q)) for q, _ in old)


def test_contextual_details_do_not_absorb_a_subject():
    assert detail_request("Please give a concise example", contextual=True)
    assert not detail_request("Please give a concise example")
    assert not detail_request(
        "Give a concise example of musical notation", contextual=True
    )


def test_explicit_repairs_require_a_recognized_topic():
    from backend.app.references import resolve

    router = {"anchors": {"memory": "explain memory", "clarify": "clarify"}}
    assert resolve(router, "By that I meant memory", []) is None
    router["contextual_routing"] = True
    prompt, route, tool = resolve(router, "By that I meant chat memory", [])
    assert (prompt, route["intent"], tool) == ("explain memory", "memory", None)
    assert (
        resolve(router, "I was referring to memory foam", [])[2].source
        == "clarification"
    )


def test_rating_verb_does_not_override_emotional_topic():
    from backend.app.relevance import route

    router = dict(
        anchors={"feedback": "rating", "affect": "mood", "unknown": "outside"},
        vocab={"affect": 0, "influence": 1, "rating": 2, "response": 3},
        labels=["affect", "feedback"],
        idf=torch.ones(4),
        bias=torch.zeros(2),
        coef=torch.eye(2, 4) * 4,
        min_gap=0.65,
        contextual_routing=True,
    )
    assert route(router, "Does a rating affect a response?")[1]["intent"] == "feedback"
    assert route(router, "Explain affect")[1]["intent"] == "affect"
    assert route(router, "Does a rating affect a response?")[1]["decision"] == "matched"
