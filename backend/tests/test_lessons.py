from backend.app.lessons import lesson_turn
from backend.app.relevance import words
from training.breadth_cases import OPENINGS, OUTSIDE, PAIRS, TRANSFER
from training.breadth_data import breadth_examples, teaching_material
from training.meaning_data import meaning_examples

MATERIAL = teaching_material()
ROUTER = {"lessons": MATERIAL, "anchors": {k: k for k in [*MATERIAL, "clarify"]}}


def test_breadth_training_separation():
    rows = breadth_examples()
    base = meaning_examples()
    assert rows[: len(base)] == base
    added = {tuple(words(q)) for q, _ in rows[len(base) :]}
    assert len(added) == 153
    assert not added.intersection(tuple(words(q)) for q, _ in base)
    prompts = [q for _, q in OPENINGS + TRANSFER] + [q for q, _, _ in PAIRS] + OUTSIDE
    held = {tuple(words(q)) for q in prompts}
    assert len(held) == 40
    assert not held.intersection(tuple(words(q)) for q, _ in rows)


def turn(message, previous=None, step=1):
    records = (
        [dict(previous, session_id="s", kind="episodic", step=1)] if previous else []
    )
    _, routing, answer = lesson_turn(ROUTER, message, records, step)
    return routing, answer


def test_pair_requires_selection_for_ambiguous_example():
    pair, reply = turn("Explain variables and attention")
    assert pair["choices"] == ["variable", "attention"]
    assert reply.source == "lesson"
    clarify, reply = turn("Give an example", pair)
    assert reply.source == "clarification"
    selected, reply = turn("second", clarify)
    assert reply.text == MATERIAL["attention"][1]
    other, reply = turn("now the other one", selected)
    assert reply.text == MATERIAL["variable"][0]
    assert turn("the second one", other, step=2)[1].source == "clarification"
    assert turn("the second one")[1].source == "clarification"


def test_lesson_bounds_and_ambiguous_pairs():
    choice, _ = turn("Explain algorithms and loops")
    unknown, reply = turn("the other one", choice)
    assert reply.source == "clarification"
    first, reply = turn("the first", unknown)
    assert reply.text == MATERIAL["algorithm"][0]
    for expected in MATERIAL["algorithm"][1:]:
        first, reply = turn("another example", first)
        assert reply.text == expected
    assert turn("another example", first)[1].source == "clarification"
    assert turn("Explain loops and loops")[1].source == "clarification"
    assert (
        turn("Describe loops and functions and variables")[1].source == "clarification"
    )
