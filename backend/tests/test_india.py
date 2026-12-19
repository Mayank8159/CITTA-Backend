from collections import Counter

from backend.app.india import COURSE, LINKS, READINGS, START, question
from backend.app.relevance import words
from training.india_cases import FRESH, OUTSIDE, RESERVED
from training.medium_india import india_rows


def test_lesson_integrity():
    rows = list(india_rows())
    assert [p[0] for _, p, _, _ in rows] == COURSE
    assert len(READINGS) == len(set(COURSE)) == 44
    assert all(link.startswith("https://") for link in READINGS)
    assert Counter(d for d, _, _, _ in rows) == dict(
        history=16, hinduism=8, buddhism=8, jainism=8, comparison=4
    )
    assert len({text for row in rows for text in row[2:]}) == 88
    train = {tuple(words(q)) for _, qs, _, _ in rows for q in qs}
    assert train.isdisjoint(tuple(words(q)) for q, _ in FRESH + RESERVED)
    assert train.isdisjoint(tuple(words(q)) for q in OUTSIDE)


def test_links_only_use_latest_session_turn():
    for lesson, links in LINKS.items():
        i = START + COURSE.index(lesson)
        for prompt, target in links.items():
            assert target in COURSE
            prior = dict(kind="episodic", subject=f"gen/v/{i}", step=2)
            assert question(prompt, [prior], 2, "v") == (target, True)
            assert not question(prompt, [prior], 2, "other")[1]
            assert not question(prompt, [prior], 3, "v")[1]
            assert not question(prompt, [dict(prior, subject=None), prior], 2, "v")[1]
            assert not question(prompt, [], 0, "v")[1]


def test_indic_diacritics():
    for text, expected in [
        ("Gītā", "Gita"),
        ("Mahāvīra", "Mahavira"),
        ("ahiṃsā", "ahimsa"),
        ("nirvāṇa", "nirvana"),
    ]:
        assert question(text, [], 0, "v") == (expected, False)
