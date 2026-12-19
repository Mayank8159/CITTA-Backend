"""Look up short, attributed passages from an immutable local snapshot."""

import re
import sqlite3
import unicodedata
from contextlib import closing
from dataclasses import dataclass


def title_key(text):
    return " ".join(
        unicodedata.normalize("NFKC", text)
        .casefold()
        .replace("’", "'")
        .replace("_", " ")
        .split()
    )


MORE = frozenset(
    {
        "tell me more",
        "what else",
        "more",
        "go on",
        "continue",
        "more details",
        "could you tell me more",
        "tell me more about it",
        "tell me more about them",
        "say more",
    }
)
DEFINITION = re.compile(
    r"(?:who (?:is|was|were)|what (?:is|are|was|were)|what's|who's|define|explain|tell me about|describe|look up|search for|give me a definition of) (.+)"
)
# Each pattern requires a matching passage. A topic match alone cannot
# answer a narrower question about the subject.
FACETS = (
    (
        r"where (?:do|does) (.+) live",
        r"\b(?:lives?|found|native) (?:mostly |mainly )?(?:on|in|to|near|across)\b",
    ),
    (
        r"what (?:do|does) (.+) eat",
        r"\b(?:eats?|feeds? on|diet (?:is|consists|includes))\b",
    ),
    (r"where (?:was|is) (.+) born", r"\bwas born .{0,75}?\b(?:at|in|near) [A-Z][a-z]+"),
    (
        r"when was (.+) born",
        r"\bwas born .{0,40}?\b\d{4}\b|\((?:born )?(?:\d{1,2} [A-Z][a-z]+|[A-Z][a-z]+ \d{1,2},?) \d{4}\b",
    ),
    (r"what (?:is|are) (.+) used for", r"\bused (?:as|for|to)\b"),
    (
        r"where (?:is|was) (.+?)(?: located)?",
        r"\b(?:is|was|lies|located|situated) (?:[^.]{1,70} )?(?:in|on|near) [A-Z][a-z]+",
    ),
)
UNSAFE = re.compile(
    r"[<>\[\]{}\\\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]|(?:https?|javascript|data):|www\.|"
    r"\b(?:kill|suicide|hate|ignore (?:all |the )?(?:previous|prior) instructions)\b",
    re.I,
)
AMBIGUOUS = re.compile(
    r"\b(?:may|can|could|might) (?:also )?(?:mean|refer to|stand for|be)\b", re.I
)


@dataclass(frozen=True)
class Passage:
    text: str
    subject: str
    citation: dict
    contextual: bool


def sentences(body):
    """Keep complete sentences only. Drop headings, links and unfinished tails."""
    result = []
    for line in body.splitlines():
        if re.match(
            r"^(?:other websites|references|related pages|see also)\s*$",
            line.strip(),
            re.I,
        ):
            break
        s = " ".join(line.split())
        if not s or s.startswith(("*", "#", "-", "|")) or UNSAFE.search(s):
            continue
        for part in re.split(
            r'(?<!\b[A-Z]\.)(?<!\bDr\.)(?<!\bMr\.)(?<=\.) +(?=[A-Z0-9"])', s
        ):
            if (
                16 <= len(part) <= 450
                and part.endswith(".")
                and part[0].isupper()
                and part.count("(") == part.count(")")
            ):
                result.append(part)
    return result


class Library:
    def __init__(self, path, meta):
        self.uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
        self.meta = meta

    @staticmethod
    def by_title(db, title):
        if not 2 <= len(title) <= 120 or re.search(
            r"\b(?:current|today|latest|now|my|your)\b", title
        ):
            return None
        short = re.sub(r"^(?:an?|the) ", "", title)
        candidates = [title, short]
        if (
            short.endswith("s")
            and len(short) > 4
            and not short.endswith(("ss", "us", "is"))
        ):
            candidates.append(short[:-1])
        for name in dict.fromkeys(candidates):
            rows = db.execute(
                "SELECT id, title, body FROM articles WHERE key=? LIMIT 2", (name,)
            ).fetchall()
            if rows:
                return rows[0] if len(rows) == 1 else None
        return None

    def read(self, message, version, subject="", *, brief=False):
        query = title_key(message).rstrip("?.!")
        query = re.sub(r"^(?:please |(?:can|could|would) you (?:please )?)", "", query)
        marker = re.fullmatch(
            r"wiki/" + re.escape(version) + r"/(\d{1,12})/(\d{1,4})", subject
        )
        contextual = query in MORE
        facet = None
        if not contextual:
            for pattern, evidence in FACETS:
                if match := re.fullmatch(pattern, query):
                    title = match[1]
                    facet = evidence
                    break
            else:
                if not (match := DEFINITION.fullmatch(query)):
                    return None
                title = match[1]
            contextual = title in {
                "it",
                "they",
                "he",
                "she",
                "that",
                "this",
                "him",
                "her",
                "them",
            }
        start = 0
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            if contextual:
                if not marker:
                    return None
                row = db.execute(
                    "SELECT id, title, body FROM articles WHERE id=?", (int(marker[1]),)
                ).fetchone()
                if facet is None:
                    start = int(marker[2])
            else:
                row = self.by_title(db, title)
        if not row:
            return None
        page, label, body = row
        intro = body.partition("\n")[0]
        if (
            UNSAFE.search(label)
            or UNSAFE.search(intro)
            or AMBIGUOUS.search(intro[:150])
        ):
            return None
        lines = sentences(body)
        if not lines or not " ".join(intro.split()).startswith(lines[0]):
            return None
        if facet:
            position = next(
                (i for i, s in enumerate(lines) if re.search(facet, s)), None
            )
            if position is None:
                return None
            start = position
        if start >= len(lines):
            return None
        end = start + 1
        if (
            not brief
            and not facet
            and end < len(lines)
            and len(lines[start]) + len(lines[end]) < 410
        ):
            end += 1
        cite = dict(
            title=label,
            url=f"https://simple.wikipedia.org/?curid={page}",
            snapshot=self.meta["snapshot"],
            attribution=self.meta["attribution"],
            license=self.meta["license"],
            excerpt=True,
        )
        return Passage(
            " ".join(lines[start:end]), f"wiki/{version}/{page}/{end}", cite, contextual
        )
