import pytest

from backend.app.indic import Indic, IndicDecoder, flexible_routes, signature, tokens
from training.indic_data import lessons
from training.indic_practice import practice


@pytest.fixture(params=["v9", "v10", "v11"])
def engine(request):
    topics, routes = [], {}
    for i, (key, domain, url, lang, questions, _, _) in enumerate(lessons()):
        topics.append((key, domain, url, lang))
        for question in questions:
            routes.setdefault(lang, {})[signature(tokens(question))] = i
    rows = list(practice()) if request.param == "v11" else []
    return Indic(
        dict(
            flexible=request.param != "v9",
            practice=rows,
            topics=topics,
            routes=routes,
            vocabulary=["pad", "start", "end"],
            weights=IndicDecoder((len(topics) + len(rows)) * 2, 3).state_dict(),
        )
    )


def test_all_indic_questions_and_context_boundaries(engine):
    for i, (_, domain, url, lang, questions, _, _) in enumerate(lessons()):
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
