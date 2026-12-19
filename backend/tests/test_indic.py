from backend.app.indic import Indic, IndicDecoder, signature, tokens
from training.indic_data import lessons


def test_all_indic_questions_and_context_boundaries():
    topics, routes = [], {}
    for i, (key, domain, url, lang, questions, _, _) in enumerate(lessons()):
        topics.append((key, domain, url, lang))
        for question in questions:
            routes.setdefault(lang, {})[signature(tokens(question))] = i
    engine = Indic(
        dict(
            topics=topics,
            routes=routes,
            vocabulary=["pad", "start", "end"],
            weights=IndicDecoder(len(topics) * 2, 3).state_dict(),
        )
    )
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
        assert (engine.route("tell me more", [recent], 2, "v") or [None])[0] is None
    assert engine.route("Diwali kab hai 2031 mein?", [], 0, "v")[1] == "unknown"
