"""Query the locally built, read-only Simple English Wikipedia index."""

import difflib
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from .library import AMBIGUOUS, UNSAFE, sentences, title_key

FOLLOW = re.compile(
    r"^(?:(?:please )?(?:tell me more|more|continue|go on|explain (?:it|this)(?: in simple words)?|aur batao)|(?:who|what|why|when|where) (?:was|is|did) (?:he|she|it|they)\b.*)$"
)
FILLER = set(
    """what where why when who which how whose does did will could can should is would was were are the this that they them and please explain define meaning mean study give tell related people with from about have answer question details simple words basic concept idea more examples everyday easy school report project beginner short introduction brief important term learn teach understand work works hindi english hinglish explain definition science history batao mujhe mein liye wala chahiye karo samjha""".split()
)


def related(db, q, title):
    """Rank explicit title mentions as background only, never answers to premises."""
    if not re.search(
        r"\b(what|why|when|which|where|who|how|learn|teach|explain|define|tell|about|study|history|meaning|timeline|talk|batao|samjha|project)\b",
        q,
    ):
        return []
    if re.search(
        r"\b(my|me personally|pretend|assume|imagine|fictional|ignore|poem|recipe|write|code|diagnose|medical|instructions|yesterday|weather)\b",
        q,
    ):
        return []
    words = list(
        dict.fromkeys(w for w in re.findall(r"[a-z]{4,32}", q) if w not in FILLER)
    )
    if not 1 <= len(words) <= 9:
        return []
    terms = [w for w in words if len(w) > 4] or words
    expr = " OR ".join('title:"' + w + '"' for w in terms)
    options = []
    for heading, body, page, part in db.execute(
        "SELECT title,body,page,part FROM docs WHERE docs MATCH ? AND part=0 AND (? IS NULL OR title=?) ORDER BY bm25(docs) LIMIT 60",
        (expr, title, title),
    ):
        key = title_key(heading)
        canonical = key
        if canonical.startswith(("the ", "a ", "an ")) or canonical in {
            "something",
            "anything",
            "nothing",
            "everything",
        }:
            continue
        if q.startswith("why ") and not re.search(
            r"\b(?:because|due to|caused by)\b", body, re.I
        ):
            continue
        if not re.search(r"(?<!\w)" + re.escape(canonical) + r"(?!\w)", q):
            continue
        count = len(canonical.split())
        if count == 1 and (
            len(canonical) < 6 or len(words) > 3 or canonical in FILLER or " of " in q
        ):
            continue
        if UNSAFE.search(heading + " " + body) or AMBIGUOUS.search(body[:120]):
            continue
        chunks = sentences(body)
        if chunks:
            options.append((min(4, count), heading, " ".join(chunks[:2]), page, part))
    return options


PREFIX = re.compile(
    r"^(?:please )?(?:who (?:is|was|were)|what (?:is|are|was|were)|what's|who's|define|explain|describe|tell me (?:more )?about|give me (?:a |an )?(?:definition|overview) of|can you explain|could you explain) (?:the |an? )?"
)


def index_path():
    return Path(os.environ.get("CITTA_V3_INDEX", "runs/v3/knowledge.sqlite"))


def match_terms(db, topic):
    if (
        " " not in topic
        and topic.isascii()
        and 7 <= len(topic) <= 32
        and topic.isalpha()
    ):
        if not db.execute("SELECT 1 FROM terms WHERE term=?", (topic,)).fetchone():
            pool = [
                r[0]
                for r in db.execute(
                    "SELECT term FROM terms WHERE term>=? AND term<? AND length(term) BETWEEN ? AND ? LIMIT 2000",
                    (topic[:3], topic[:3] + "{", len(topic) - 2, len(topic) + 2),
                )
            ]
            possible = difflib.get_close_matches(topic, pool, 1, cutoff=0.76)
            if possible:
                return possible[0]
    return topic


def search(message, prior=None, *, title=None):
    path = index_path()
    q = title_key(message).strip(" ?!.")
    if re.fullmatch(r"(?:hi|hello|hey|thanks|good morning|good night)", q):
        return []
    if not path.is_file() or re.search(
        r"\b(?:today|current|latest|now|tomorrow|yesterday|your|my)\b", q
    ):
        return []
    previous = prior or {}
    follow = bool(FOLLOW.fullmatch(q))
    raw = previous.get("title", "") if follow else PREFIX.sub("", q)
    topic = " ".join(re.findall(r"[\w]+", title_key(raw)))
    if not 2 <= len(topic) <= 128 or len(topic.split()) > 20:
        return []
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        chosen = match_terms(db, topic)

        def fetch(expr, lead):
            rows = db.execute(
                "SELECT title,body,page,part FROM docs WHERE docs MATCH ? AND (?=0 OR part=0) AND (? IS NULL OR title=?) ORDER BY bm25(docs,8,1) LIMIT 48",
                (expr, lead, title, title),
            )
            for heading, body, page, part in rows:
                if (
                    UNSAFE.search(body)
                    or AMBIGUOUS.search(body[:120])
                    or UNSAFE.search(heading)
                ):
                    continue
                yield heading, body, page, part

        options = []
        if not follow and len(topic.split()) <= 8:
            for heading, body, page, part in fetch(f'title:"{chosen}"', 1):
                exact = " ".join(re.findall(r"\w+", title_key(heading))) == chosen
                alias = q.startswith("who was ") and re.search(
                    r"\b(?:known as|known by the title|called)\s+(?:the\s+)?"
                    + re.escape(chosen)
                    + r"(?=[.,; ]|$)",
                    body,
                    re.I,
                )
                if not exact and not alias:
                    continue
                parts = sentences(re.sub(r"\bc\. (?=\d)", "circa ", body))
                if parts:
                    options.append(
                        (12 if alias else 10, heading, " ".join(parts[:2]), page, part)
                    )
        if follow and previous:
            for heading, body, page, part in db.execute(
                "SELECT title,body,page,part FROM docs WHERE docs MATCH ? AND page=? AND part>? ORDER BY part LIMIT 8",
                (f'title:"{chosen}"', previous["page"], previous["part"]),
            ):
                parts = sentences(body)
                if parts and not UNSAFE.search(body):
                    options.append((10, heading, " ".join(parts[:2]), page, part))
                    break
        if not options and not follow and len(chosen) >= 5 and PREFIX.match(q):
            terms = [chosen]
            if chosen.endswith(("ence", "ance")):
                terms.append(chosen[:-2] + "t")
            for heading, body, page, part in fetch(
                " OR ".join(f'body:"{term}"' for term in terms), 0
            ):
                for snippet in sentences(body.replace(" ()", "")):
                    if " " in chosen and re.search(
                        r"\b(?:is|was|are|were) (?:the |an? )?"
                        + re.escape(chosen)
                        + r"\b",
                        snippet,
                        re.I,
                    ):
                        options.append(
                            (8 if part == 0 else 6, heading, snippet, page, part)
                        )
                    for term in terms:
                        if re.search(
                            r"\b"
                            + re.escape(term)
                            + r"\s+(?:\([^)]{3,80}\)|means\b|is (?:the |a |an )|refers to\b)",
                            snippet,
                            re.I,
                        ):
                            options.append((5, heading, snippet, page, part))
        if not options and not follow:
            options = related(db, q, title)
    hits = []
    for score, heading, snippet, page, part in sorted(options, key=lambda row: -row[0]):
        if any(hit["page"] == page for hit in hits):
            continue
        hits.append(
            dict(
                title=heading,
                url=f"https://simple.wikipedia.org/?curid={page}",
                passage=snippet,
                license="https://creativecommons.org/licenses/by-sa/3.0/",
                snapshot="2023-11-01",
                attribution="Simple English Wikipedia contributors",
                page=page,
                part=part,
                matched_term=chosen,
                corrected=chosen != topic,
                background=score < 5,
            )
        )
    return hits[:3]
