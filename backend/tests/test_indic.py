import pytest

from backend.app.indic import Indic, IndicDecoder, flexible_routes, signature, tokens
from backend.app.indic_answers import ANSWERS, grade
from training.indic_daily import course
from training.indic_data import lessons
from training.indic_practice import practice


@pytest.fixture(params=["v9", "v10", "v11", "v12"])
def engine(request):
    topics, routes = [], {}
    everyday = request.param == "v12"
    for i, (key, domain, url, lang, questions, _, _) in enumerate(course(everyday)):
        topics.append((key, domain, url, lang))
        for question in questions:
            routes.setdefault(lang, {})[signature(tokens(question))] = i
    rows = list(practice()) if request.param in {"v11", "v12"} else []
    return Indic(
        dict(
            flexible=request.param != "v9",
            everyday=everyday,
            practice=rows,
            topics=topics,
            routes=routes,
            vocabulary=["pad", "start", "end"],
            weights=IndicDecoder((len(topics) + len(rows)) * 2, 3).state_dict(),
        )
    )


def test_all_indic_questions_and_context_boundaries(engine):
    for i, (_, domain, url, lang, questions, _, _) in enumerate(
        course(engine.everyday)
    ):
        for question in questions:
            assert engine.route(question, [], 0, "v") == (2 * i, domain, url, lang)
        recent = dict(kind="episodic", subject=f"indic/v/{i}/0", step=2)
        assert engine.route("tell me more", [recent], 2, "v")[0] == 2 * i + 1
        assert engine.route("tell me more", [recent], 3, "v") is None
        assert engine.route("tell me more", [recent], 2, "other") is None
        assert (
            engine.route("tell me more", [dict(kind="episodic"), recent], 2, "v")
            is None
        )
        recent["subject"] = f"indic/v/{i}/1"
        if i in engine.practice:
            for depth, prompt in [(2, "quiz me"), (3, "show answer")]:
                result = engine.route(prompt, [recent], 2, "v")
                assert engine.position(result[0]) == (i, depth)
                assert engine.route(prompt, [recent], 3, "v") is None
                assert engine.route(prompt, [recent], 2, "old") is None
                recent["subject"] = f"indic/v/{i}/{depth}"
            assert engine.route("show answer", [recent], 2, "v") is None
        assert (engine.route("tell me more", [recent], 2, "v") or [None])[0] is None
    assert engine.route("Diwali kab hai 2031 mein?", [], 0, "v")[1] == "unknown"


def test_quiz_feedback_requires_current_v12_question(engine):
    row = engine.route("नालंदा", [], 0, "v")[0] // 2
    recent = [dict(kind="episodic", subject=f"indic/v/{row}/2", step=3)]
    assert engine.route("Bihar", [], 3, "v") is None
    assert engine.route("Bihar", recent, 4, "v") is None
    assert engine.route("Bihar", recent, 3, "other") is None
    if not engine.everyday:
        expected = None if engine.practice else (None, "unknown", None, "hi")
        assert engine.route("Bihar", recent, 3, "v") == expected
        return
    for answer, verdict, depth in [
        ("Bihar", "correct", 3),
        ("Delhi", "retry", 2),
        ("Bihar or Delhi", "ungraded", 2),
    ]:
        result = engine.route(answer, recent, 3, "v")
        assert result[1] == verdict
        assert engine.position(result[0]) == (row, depth)
    assert engine.route("और गांधी", recent, 3, "v") == engine.route("गांधी", [], 0, "v")
    assert engine.route("stop", recent, 3, "v") is None


def test_grade_requires_complete_answer():
    assert {item[0] for i, item in enumerate(lessons()) if i in practice()} == set(
        ANSWERS
    )
    for key, (accepted, rejected) in ANSWERS.items():
        for answer in accepted.split("|"):
            assert grade(key, answer) == "correct"
            assert grade(key, "not " + answer) is None
            assert grade(key, answer + " या कुछ और") is None
        for answer in filter(None, rejected.split("|")):
            assert grade(key, answer) == "retry"


def test_flexible_matching_requires_opt_in_and_respects_context(engine):
    match = engine.route("कौन थे भगवान महावीर?", [], 0, "v")
    if not engine.flexible:
        assert match[0] is None
        return
    assert match == engine.route("भगवान महावीर कौन थे", [], 0, "v")
    row = match[0] // 2
    previous = [dict(kind="episodic", subject=f"indic/v/{row}/0", step=3)]
    assert engine.route("उन्होंने क्या सिखाया?", previous, 3, "v")[0] == match[0] + 1
    assert engine.route("उन्होंने क्या सिखाया?", previous, 4, "v")[0] is None
    for text in (
        "उन्हें ज्ञान कहाँ मिला?",
        "महावीर कब पैदा हुए?",
        "और महावीर की उम्र?",
        "महावीर महावीर",
    ):
        assert engine.route(text, previous, 3, "v")[0] is None


def test_flexible_index_rejects_ambiguous_word_order():
    with pytest.raises(ValueError, match="Ambiguous"):
        flexible_routes({"mix": {"ramayan kisne likhi": 0, "kisne likhi ramayan": 1}})
