"""Deterministic routing and offline reference tests without model downloads."""

import sqlite3
from contextlib import closing

import pytest

from backend.app.calculator import average_speed
from backend.app.large_runtime import choose
from backend.app.library import Library, title_key
from training.large_data import lessons

QUESTIONS = [(topic, qs) for topic, qs, _ in lessons()]


@pytest.mark.parametrize(
    "prefix,style",
    [("", "neutral"), ("I'm worried. ", "gentle"), ("I'm excited. ", "upbeat")],
)
def test_curriculum_routing(prefix, style):
    for i, (_, qs) in enumerate(QUESTIONS):
        for q in qs:
            plan = choose(QUESTIONS, prefix + q, {}, "v1")
            assert plan and plan.topic == i and plan.style == style, q


@pytest.mark.parametrize(
    "query",
    [
        '"I am happy. Help me decide"',
        "My friend is nervous about an interview",
        "I am not excited about my job interview",
        "Who invented email?",
        "Help me prepare for an interview and write an email",
        "I don't want to make friends",
        "Tell me more",
    ],
)
def test_unsupported_or_ambiguous_request(query):
    assert choose(QUESTIONS, query, {}, "v1") is None


def test_one_turn_style_and_detail():
    recent = dict(subject="style/v1/gentle")
    assert choose(QUESTIONS, "Job interview tips", recent, "v1").style == "gentle"
    assert (
        choose(QUESTIONS, "I'm happy. Job interview tips", recent, "v1").style
        == "upbeat"
    )
    assert choose(QUESTIONS, "Job interview tips", recent, "v2").style == "neutral"
    assert (
        choose(QUESTIONS, "Tell me more", dict(subject="large/v1/0/0"), "v1").index == 3
    )
    for marker in ("large/v1/0/1", "large/v1/999/0", "large/v2/0/0", "wiki/v1/0/0"):
        assert choose(QUESTIONS, "Go on", dict(subject=marker), "v1") is None


@pytest.fixture()
def library(tmp_path):
    path = tmp_path / "reference index.sqlite"
    entries = [
        (
            "Sea bird",
            "Sea birds are imaginary animals. A sea bird eats small fish.\n\nDetails\nIt lives in coastal caves. The final words are incomplete",
        ),
        ("Zeta", "Zeta may refer to:\nZeta is the name of a storm."),
        ("Unsafe", "This starts a <script>dangerous action</script>."),
        ("Broken", "Read https://example.com/path for advice."),
        ("Fog", "An ambiguous page about fog."),
        ("FOG", "An unrelated acronym for a game."),
        (
            "Grace Example",
            "Grace Example was a musician. She was born in London in 1842.",
        ),
    ]
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE articles(id INTEGER PRIMARY KEY, title TEXT,key TEXT,body TEXT)"
        )
        db.executemany(
            "INSERT INTO articles VALUES(?,?,?,?)",
            [
                (i, title, title_key(title), text)
                for i, (title, text) in enumerate(entries, 1)
            ],
        )
        db.commit()
    return Library(
        path, dict(snapshot="2023-11-01", license="sample", attribution="authors")
    )


def test_followups_only_from_current_version(library):
    a = library.read("What is a sea bird?", "m")
    assert a.citation["title"] == "Sea bird" and a.citation["url"].endswith("curid=1")
    b = library.read("Tell me more", "m", a.subject)
    assert b.text == "It lives in coastal caves."
    assert library.read("Tell me more", "m", b.subject) is None
    assert library.read("Tell me more", "other", a.subject) is None
    assert library.read("Tell me more", "m", "wiki/m/0/0") is None
    assert (
        library.read("What does it eat?", "m", a.subject).text
        == "A sea bird eats small fish."
    )
    assert library.read("Where do sea birds live?", "m").text == b.text
    assert library.read("Where was it born?", "m", a.subject) is None
    assert (
        library.read("Where was Grace Example born?", "m").text
        == "She was born in London in 1842."
    )


@pytest.mark.parametrize(
    "message",
    [
        "What is zeta?",
        "What is unsafe?",
        "Look up broken",
        "Tell me about fog",
        "Look up ' OR 1=1 --",
        "What is the current sea bird?",
        "Why is a sea bird blue?",
        "What does it eat?",
        "What is a sea bird made of?",
    ],
)
def test_no_basis_for_reference(library, message):
    assert library.read(message, "m") is None


def test_gentle_excerpt_preserves_the_next_sentence(library):
    intro = library.read("Describe a sea bird", "v", brief=True)
    assert intro.text == "Sea birds are imaginary animals."
    assert library.read("More", "v", intro.subject).text.startswith("A sea bird eats")


@pytest.mark.parametrize(
    "query,expected",
    [
        ("Find the speed for 8 km in 90 minutes", "16/3 km/h"),
        ("I ran 1.5 miles in 15 min. What was my average speed?", "6 mi/h"),
        ("A cyclist covers 300 metres in 0.5 minutes, what is the speed?", "10 m/s"),
        (
            "The train travels 70 kilometers in 0 hours. What is its average speed?",
            "undefined",
        ),
    ],
)
def test_rate_reasoning(query, expected):
    assert expected in average_speed(query)


@pytest.mark.parametrize(
    "query",
    [
        "Calculate average speed for 5 kg in 2 minutes",
        "Average speed for 6 km in -2 minutes",
        "I ran 2 km in 4 minutes. What was my heart rate?",
        "Average speed for 50 km in 30 minutes then double the price",
    ],
)
def test_no_partial_speed_calculations(query):
    assert average_speed(query) is None
