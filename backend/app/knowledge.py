"""Small, offline, source-linked knowledge tools. Only match supported question forms."""

import math
import re
from dataclasses import dataclass

PLANETS = "Mercury Venus Earth Mars Jupiter Saturn Uranus Neptune".split()
ORDER = "first second third fourth fifth sixth seventh eighth".split()
TYPES = ["terrestrial planet"] * 4 + ["gas giant"] * 2 + ["ice giant"] * 2
NASA = "https://science.nasa.gov/solar-system/planets/"
WIND = "https://science.nasa.gov/heliophysics/focus-areas/heliosphere/"
NAMES = "|".join(p.lower() for p in PLANETS)


@dataclass(frozen=True)
class Answer:
    text: str
    source: str
    reference: str | None = None
    subject: str | None = None


def planet(i):
    article = "an" if TYPES[i] == "ice giant" else "a"
    return Answer(
        f"{PLANETS[i]} is the {ORDER[i]} planet from the Sun and {article} {TYPES[i]}.",
        "knowledge",
        NASA,
        PLANETS[i],
    )


def facts(query, records):
    q = " ".join(query.casefold().split()).rstrip("?.!")
    q = re.sub(r"^(?:please |can you |could you )", "", q)
    if re.fullmatch(r"(?:what is|define|explain|tell me about) (?:the )?solar wind", q):
        return Answer(
            "The solar wind is a stream of charged particles flowing outward from the Sun.",
            "knowledge",
            WIND,
        )
    if q in {
        "how many planets are there in the solar system",
        "how many planets are in our solar system",
        "list the planets",
        "list the planets in order",
        "what are the planets in order",
    }:
        return Answer(
            "The eight planets in order from the Sun are "
            + ", ".join(PLANETS[:-1])
            + " and Neptune.",
            "knowledge",
            NASA,
        )
    m = re.fullmatch(
        r"(?:which|what) planets are (?:the )?(gas giants|ice giants|terrestrial planets)",
        q,
    )
    if m:
        names = [p for p, t in zip(PLANETS, TYPES) if t + "s" == m[1]]
        return Answer(
            ", ".join(names[:-1]) + " and " + names[-1] + " are " + m[1] + ".",
            "knowledge",
            NASA,
        )
    m = re.fullmatch(
        r"(?:which planet is|what is|what planet is|name) (?:the )?("
        + "|".join(ORDER)
        + r")(?: planet)? from the sun",
        q,
    )
    if m:
        return planet(ORDER.index(m[1]))
    m = re.fullmatch(
        rf"(?:what is|describe|tell me about|what (?:kind|type) of planet is|where is) ({NAMES})",
        q,
    )
    if m:
        return planet(PLANETS.index(m[1].title()))
    m = re.fullmatch(
        rf"(?:which|what) (?:planet|world) (?:comes|is|orbits) (?:immediately |right |just )?(before|after|inside|outside) ({NAMES}|it|that)(?:'s orbit)?",
        q,
    )
    if m:
        name = m[2].title()
        if name in ("It", "That"):
            latest = next((r for r in records if r.get("kind") == "episodic"), {})
            name = latest.get("subject")
            if name not in PLANETS:
                return Answer("Which planet do you mean?", "clarification")
        i = PLANETS.index(name) + (1 if m[1] in ("after", "outside") else -1)
        if 0 <= i < len(PLANETS):
            return planet(i)
        return Answer(
            f"No planet comes {m[1]} {name} in order from the Sun.",
            "knowledge",
            NASA,
            name,
        )
    m = re.fullmatch(
        rf"(?:which|what|how many) planets (?:are |lie )?between ({NAMES}) and ({NAMES})",
        q,
    )
    if m:
        a, b = sorted(PLANETS.index(x.title()) for x in m.groups())
        if a == b:
            return Answer("Please specify two different planets.", "clarification")
        middle = PLANETS[a + 1 : b]
        return Answer(
            f"Planets between {PLANETS[a]} and {PLANETS[b]} in order from the Sun ({len(middle)}): "
            + (", ".join(middle) or "none")
            + ".",
            "knowledge",
            NASA,
        )
    m = re.fullmatch(
        rf"which (?:planet )?is (closer to|farther from) the sun[,:]? ({NAMES}) or ({NAMES})",
        q,
    )
    if m:
        if m[2] == m[3]:
            return Answer("Please specify two different planets.", "clarification")
        indices = [PLANETS.index(x.title()) for x in (m[2], m[3])]
        return planet(min(indices) if m[1] == "closer to" else max(indices))
    return None


# Small synonym groups for lexical lookup, independent of the dialogue model.
SYNONYMS = {
    word: group[0]
    for group in [
        ("meeting", "meetings", "appointment", "appointments"),
        ("exam", "exams", "test", "tests"),
        ("venue", "location", "place"),
        ("deadline", "due", "deadlines"),
        ("class", "course", "lesson"),
        ("project", "projects"),
        ("trip", "journey", "travel"),
    ]
    for word in group
}
STOP = set(
    "what when where who how is was are my the a an of about in on at me for and do you remember did i tell saved save note notes recall please find from".split()
)


def terms(text):
    return {
        SYNONYMS.get(w, w) for w in re.findall(r"\w+", text.casefold()) if w not in STOP
    }


def relevance(record, query):
    if not query:
        return 0.0
    labels = terms(record.get("title", "") + " " + " ".join(record.get("tags", [])))
    body = terms(record["description"])
    matched = query & (labels | body)
    coverage = len(matched) / len(query)
    precision = len(matched) / math.sqrt(len(query) * max(1, len(labels | body)))
    return 0.6 * coverage + 0.25 * precision + 0.15 * len(query & labels) / len(query)


def recall(query, records):
    location = re.fullmatch(
        r"where (?:is|was) my (.+?) (?:being |going to be )?held\??",
        query.strip(),
        re.I,
    )
    if location and any(r.get("kind") == "semantic" for r in records):
        query = "recall " + location[1] + " venue"
    m = re.fullmatch(
        r"(?:recall|find my note about|what do you remember about|what did i save about|look up my notes on)\s+(.+)",
        query.strip(),
        re.I,
    )
    if not m:
        return None
    keywords = terms(m[1])
    if not keywords:
        return Answer("Which saved topic should I look up?", "clarification")
    matches = sorted(
        ((relevance(r, keywords), r) for r in records if r.get("kind") == "semantic"),
        key=lambda x: x[0],
        reverse=True,
    )
    if not matches or matches[0][0] < 0.62:
        return Answer("I could not find a matching saved note.", "memory")
    if len(matches) > 1 and matches[0][0] - matches[1][0] < 0.08:
        return Answer(
            "Several saved notes match. Can you add another keyword?", "clarification"
        )
    record = matches[0][1]
    return Answer("Saved note · " + record["description"], "memory", record["id"])
