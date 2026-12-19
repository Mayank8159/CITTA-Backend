from backend.app.medium_facts import ATOMS, GROUP, PLACE, compose
from backend.app.medium_records import ELEMENTS
from backend.app.relevance import words
from training.medium_facts_eval import CONTROL, NEW, QUESTIONS
from training.medium_v7 import additional


def test_all_elements_round_trip():
    assert len(ELEMENTS) == 118
    for number, (symbol, name) in enumerate(ELEMENTS, 1):
        assert ATOMS[name.lower()] == ATOMS[symbol.lower()] == number
        by_number = compose(f"Element {number}", [], 0)
        assert by_number.subject == f"atom/{number}"
        assert compose(f"What is the chemical symbol for {name}?", [], 0) == by_number
        assert compose(f"Which element is {symbol}?", [], 0) == by_number


def test_comparison_order_and_symbols():
    for first, second in [("Fe", "C"), ("carbon", "iron")]:
        assert (
            "difference is 20."
            in compose(f"Which has more protons, {first} or {second}?", [], 0).text
        )
    assert "Cobalt" in compose("What element is Co?", [], 0).text
    assert compose("What element is CO?", [], 0).source == "clarification"
    assert compose("What is element 0?", [], 0) is None


def test_immediate_subject_and_boundaries():
    for subject, prompt, expected in [
        ("atom/8", "What comes next?", "Fluorine"),
        ("place/nepal", "What is its capital?", "Kathmandu"),
    ]:
        record = dict(kind="episodic", step=3, subject=subject)
        assert expected in compose(prompt, [record], 3).text
        assert compose(prompt, [record], 4) is None
        assert compose(prompt, [dict(record, subject=None), record], 3) is None
        assert compose(prompt, [], 3) is None
    for number, q in [(1, "what comes before it"), (118, "what comes after it")]:
        assert (
            compose(q, [dict(kind="episodic", step=1, subject=f"atom/{number}")], 1)
            is None
        )


def test_dimension_checks_and_decimal_accuracy():
    assert compose("convert 0.000000001 km to mm", [], 0).text.endswith("0.001 mm.")
    assert compose("0 kg to grams", [], 0).text.endswith("0 g.")
    for q in ["100 mL to metres", "1 Mg to kg", "0.5 kg in liters"]:
        assert compose(q, [], 0).source == "clarification"
    for q in [
        "1e10 km in m",
        "-4 cm to m",
        "1/2 kg to g",
        "2 tons to kg",
        "1,5 L to mL",
    ]:
        assert compose(q, [], 0) is None


def test_composed_questions():
    for q, fragment in QUESTIONS:
        assert fragment in compose(q, [], 0).text, q
    for q in CONTROL:
        result = compose(q, [], 0)
        assert result is None or result.source == "clarification"
    assert "Accra" in compose("What is the capital of Ghana?", [], 0).text
    assert "Lima" in compose("Name the capitals of Peru and Morocco", [], 0).text
    assert len(PLACE) == 60
    assert len(GROUP) >= 60


def test_new_wording_excludes_classifier_aliases():
    aliases = [tuple(words(q)) for _, qs in additional() for q in qs]
    assert len(set(aliases)) == len(aliases) == 64
    assert not set(aliases).intersection(tuple(words(q)) for q, _ in NEW)
