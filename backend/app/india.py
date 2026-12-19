"""Topic links for the Indian history and traditions lessons in Medium v8."""

import re
import unicodedata

from .medium import normalize

# Lesson identifiers follow the pinned v4 set. The export validates their order.
START = 136
COURSE = [
    "indian history",
    "indus valley civilization",
    "dholavira",
    "maurya empire",
    "ashoka",
    "ashoka's edicts",
    "chola dynasty",
    "vijayanagara empire",
    "mughal empire",
    "akbar",
    "east india company",
    "revolt of 1857",
    "mahatma gandhi",
    "salt march",
    "quit india movement",
    "indian independence movement",
    "hinduism",
    "vedas",
    "bhagavad gita",
    "bhakti",
    "dharma in hinduism",
    "moksha in hinduism",
    "karma in hinduism",
    "hindu worship",
    "buddhism",
    "buddha",
    "four noble truths",
    "eightfold path",
    "nirvana in buddhism",
    "dharma in buddhism",
    "three jewels of buddhism",
    "sangha",
    "jainism",
    "mahavira",
    "tirthankara",
    "ahimsa in jainism",
    "aparigraha",
    "anekantavada",
    "five vows of jainism",
    "three jewels of jainism",
    "what is dharma",
    "what is ahimsa",
    "compare buddhism and jainism",
    "what are the three jewels",
]

# Context changes select another learned topic, never an answer string.
LINKS = {
    "indus valley civilization": {
        "a city in india": "dholavira",
        "give me an indian example": "dholavira",
    },
    "ashoka": {
        "who founded his empire": "maurya empire",
        "his edicts": "ashoka's edicts",
        "what were his edicts": "ashoka's edicts",
    },
    "akbar": {"who founded his empire": "mughal empire"},
    "mahatma gandhi": {
        "his salt march": "salt march",
        "what was his salt march": "salt march",
    },
    "hinduism": {
        "its sacred texts": "vedas",
        "its scriptures": "vedas",
        "how do they worship": "hindu worship",
    },
    "buddhism": {
        "who was its founder": "buddha",
        "its four truths": "four noble truths",
        "its three jewels": "three jewels of buddhism",
    },
    "buddha": {
        "what did he teach": "four noble truths",
        "his teachings": "four noble truths",
    },
    "four noble truths": {
        "what is the path": "eightfold path",
        "what path": "eightfold path",
    },
    "jainism": {
        "its vows": "five vows of jainism",
        "what are its vows": "five vows of jainism",
        "its three jewels": "three jewels of jainism",
    },
    "mahavira": {"what did he teach": "five vows of jainism"},
}
for concept, choices in [
    (
        "what is dharma",
        {"hinduism": "dharma in hinduism", "buddhism": "dharma in buddhism"},
    ),
    (
        "what are the three jewels",
        {"jainism": "three jewels of jainism", "buddhism": "three jewels of buddhism"},
    ),
    ("what is ahimsa", {"jainism": "ahimsa in jainism"}),
]:
    for previous in [concept, *choices.values()]:
        for tradition, topic in choices.items():
            LINKS.setdefault(previous, {})["in " + tradition] = topic
            LINKS[previous]["what about " + tradition] = topic
            if previous == concept:
                LINKS[previous][tradition] = topic


def question(message, records, step, version):
    plain = "".join(
        c for c in unicodedata.normalize("NFD", message) if not unicodedata.combining(c)
    )
    q = normalize(plain)
    recent = next((r for r in records if r.get("kind") == "episodic"), {})
    match = re.fullmatch(
        r"gen/" + re.escape(version) + r"/([0-9]{1,4})(?:/1)?",
        recent.get("subject") or "",
    )
    if match and recent.get("step") == step:
        pos = int(match[1]) - START
        if 0 <= pos < len(COURSE):
            linked = LINKS.get(COURSE[pos], {}).get(q)
            if linked:
                return linked, True
    return plain, False


# A reading link for each lesson, in the validated course order.
_MET = "https://www.metmuseum.org/essays/"
_NAM = "https://www.nam.ac.uk/explore/"
_WH = "https://whc.unesco.org/en/list/"
_GANDHI = "https://culture.gov.in/mahatma-gandhi"
READINGS = [
    "https://www.indiainla.gov.in/page/know-your-india/",
    _WH + "1645/",
    _WH + "1645/",
    _MET + "mauryan-empire-ca-323-185-b-c",
    _MET + "mauryan-empire-ca-323-185-b-c",
    _MET + "mauryan-empire-ca-323-185-b-c",
    _WH + "250/",
    _WH + "241/",
    "https://panipat.gov.in/first-battle/",
    _MET + "the-art-of-the-mughals-before-1600",
    _NAM + "armies-east-india-company",
    _NAM + "why-did-indian-mutiny-happen",
    _GANDHI,
    "https://rajghat.gov.in/chronology",
    "https://www.indiainla.gov.in/page/know-your-india/",
    _NAM + "independence-and-partition-1947",
] + [
    "https://pluralism.org/" + slug
    for slug in """
what-is-hinduism veda-scripture-and-authority bhagavad-gita bhakti-the-way-of-devotion
dharma-the-social-order moksha karma-the-way-of-action lamp-offerings-hindu-worship
introduction-to-buddhism the-path-of-awakening four-noble-truths eightfold-noble-path
nirvana the-dharma-the-teachings-of-the-buddha the-three-treasures the-three-treasures
introduction-to-jainism bhagavan-mahavira tirthankara ahimsa-in-daily-life
aparigraha anekantavada-the-relativity-of-views mahavratas an-ethic-for-living
dharma ahimsa-in-daily-life introduction-to-jainism an-ethic-for-living
""".split()
]
