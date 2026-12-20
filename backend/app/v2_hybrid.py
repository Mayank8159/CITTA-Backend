"""Deterministic, bounded tools, lexical evidence and state analogies for CITTA."""

import math
import re
import sqlite3
import statistics
from collections import Counter
from contextlib import closing
from datetime import date
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .calculator import calculate
from .library import Library
from .v2_model import LABELS


def words(s):
    return [
        w
        for w in re.findall(r"\w+", s.casefold())
        if w
        not in {
            "the",
            "a",
            "an",
            "is",
            "what",
            "where",
            "when",
            "was",
            "how",
            "do",
            "does",
            "of",
            "to",
            "in",
            "are",
            "about",
            "tell",
            "me",
            "who",
            "and",
            "for",
            "please",
            "explain",
        }
    ][:512]


def index(path, owner, title, body):
    """One private index per owner. Replace only the matching document."""
    dbpath = Path(path) / f"{owner}.sqlite"
    dbpath.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(dbpath)) as db, db:
        db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(title,body,digest UNINDEXED)"
        )
        db.execute("DELETE FROM docs WHERE title=?", (title,))
        parts = body.split()
        for i in range(0, len(parts), 120):
            chunk = " ".join(parts[i : i + 144])
            key = sha256(chunk.encode()).hexdigest()
            if not db.execute("SELECT 1 FROM docs WHERE digest=?", (key,)).fetchone():
                db.execute("INSERT INTO docs VALUES(?,?,?)", (title, chunk, key))
    return title


def search(path, owner, query):
    terms = list(dict.fromkeys(words(query)))[:16]
    file = Path(path) / f"{owner}.sqlite"
    if not terms or not file.is_file():
        return []
    with closing(sqlite3.connect(file)) as db:
        rows = db.execute(
            "SELECT title,body,digest,bm25(docs,2,1,0) FROM docs WHERE docs MATCH ? ORDER BY 4 LIMIT 20",
            (" OR ".join('"' + w + '"' for w in terms),),
        ).fetchall()
    vectors = [Counter(words(t + " " + b)) for t, b, *_ in rows]
    df = Counter(w for v in vectors for w in v)

    def vector(v):
        return {
            w: n * (1 + math.log((len(rows) + 1) / (df[w] + 1))) for w, n in v.items()
        }

    def norm(v):
        return math.sqrt(sum(x * x for x in v.values())) or 1

    q = vector(Counter(terms))
    hits = []
    for i, ((title, body, key, _), v) in enumerate(zip(rows, vectors, strict=True)):
        v = vector(v)
        cosine = sum(v.get(w, 0) * x for w, x in q.items()) / (norm(v) * norm(q))
        coverage = len(q.keys() & v.keys()) / len(q)
        score = 0.65 * coverage + 0.25 * cosine + 0.1 / (i + 1)
        hits.append(dict(title=title, text=body, digest=key, score=score))
    return sorted(hits, key=lambda x: -x["score"])[:3]


def wiki(file, query, subject=""):
    if not file or not Path(file).is_file():
        return None
    lib = Library(
        Path(file),
        dict(
            snapshot="2023-11-01",
            attribution="Simple English Wikipedia contributors",
            license="https://creativecommons.org/licenses/by-sa/3.0/",
        ),
    )
    return lib.read(query, "v2", subject)


def compute(message):
    """Parse only bounded numerals, dates, operation names and units. No code evaluation."""
    s = message.strip().lower().rstrip("?")
    if len(s) > 160:
        return None
    s = re.sub(r"^(what is|calculate|compute) ", "", s)
    number = r"(-?\d{1,9}(?:\.\d{1,6})?)"
    if m := re.fullmatch(number + r"% of " + number, s):
        return str(Fraction(m[1]) * Fraction(m[2]) / 100)
    if m := re.fullmatch(r"(mean|median|stdev|sum|min|max) ([-\d., ]+)", s):
        values = [float(v) for v in re.split("[, ]+", m[2]) if re.fullmatch(number, v)]
        if len(values) != len(re.split("[, ]+", m[2])) or not values:
            raise ValueError
        return str(
            dict(
                mean=statistics.mean,
                median=statistics.median,
                stdev=statistics.pstdev,
                sum=sum,
                min=min,
                max=max,
            )[m[1]](values)
        )
    if m := re.fullmatch(r"days between (\d{4}-\d\d-\d\d) and (\d{4}-\d\d-\d\d)", s):
        return str(abs((date.fromisoformat(m[1]) - date.fromisoformat(m[2])).days))
    if m := re.fullmatch(
        number + r" (km|m|cm|kg|g|h|min|s) (?:to|in) (km|m|cm|kg|g|h|min|s)", s
    ):
        for units in (
            dict(km=1000, m=1, cm=0.01),
            dict(kg=1000, g=1),
            dict(h=3600, min=60, s=1),
        ):
            if m[2] in units and m[3] in units:
                return f"{float(m[1]) * units[m[2]] / units[m[3]]:.10g} {m[3]}"
        raise ValueError
    if m := re.fullmatch(r"(sin|cos|sqrt|log) " + number, s):
        return str(getattr(math, m[1])(float(m[2])))
    if m := re.fullmatch(r"(true|false) (and|or|xor) (true|false)", s):
        a, b = m[1] == "true", m[3] == "true"
        return str({"and": a and b, "or": a or b, "xor": a != b}[m[2]])
    if m := re.fullmatch(r"probability (\d{1,6}) (?:of|out of) (\d{1,6})", s):
        if not 0 <= int(m[1]) <= int(m[2]):
            raise ValueError
        return str(Fraction(int(m[1]), int(m[2])))
    if m := re.fullmatch(r"(differentiate|integrate) x\^(\d{1,2})", s):
        import sympy as sp

        x = sp.Symbol("x")
        f = x ** int(m[2])
        return (
            str(sp.diff(f, x))
            if m[1] == "differentiate"
            else str(sp.integrate(f, x)) + " + C"
        )
    if m := re.fullmatch(
        r"solve (-?\d{1,6})x\s*([+-])\s*(\d{1,6})\s*=\s*(-?\d{1,6})", s
    ):
        return "x = " + str(Fraction(int(m[4]) - int(m[2] + m[3]), int(m[1])))
    if s in ("python sort", "python length", "python sum"):
        return {
            "python sort": "sorted(items)",
            "python length": "len(items)",
            "python sum": "sum(items)",
        }[s]
    return calculate(message, advanced=True)


CUES = (
    "happy|delighted|excited|joyful",
    "sad|down|lonely|miserable",
    "angry|furious|annoyed",
    "scared|worried|afraid|nervous",
    "curious|interested",
    "calm|relaxed",
    "surprised|amazed|astonished",
    "neutral",
)


def mood(text, previous=None):
    phrase = re.sub(r"\b(?:not|never|no longer)\s+(?:very )?\w+", "", text.lower())
    level = 0.95 if re.search(r"\b(very|really|so)\b|!", phrase) else 0.7
    vals = {
        k: max(
            level if re.search(r"\b(?:" + cue + r")\b", phrase) else 0,
            0.35 * (previous or {}).get(k, 0),
        )
        for k, cue in zip(LABELS, CUES, strict=True)
    }
    intensity = max(vals.values())
    if not intensity:
        vals["neutral"] = 1.0
    negative = max(vals[k] for k in LABELS[1:4])
    sentiment = vals["joy"] - negative
    return dict(
        scores=vals,
        intensity=intensity,
        sentiment=sentiment,
        uncertainty=1 - abs(sentiment) if negative or vals["joy"] else 1 - intensity,
        style="gentle"
        if negative > 0.2
        else "upbeat"
        if sentiment > 0.2
        else "neutral",
    )


def simulate(signal, prior, persistence, steps):
    rows = []
    for _ in range(steps):
        retained = prior * persistence
        current = retained + (1 - persistence) * signal
        conflict = abs(prior - signal) / 2
        care = max(0, -current)
        rows.append(
            dict(
                citta=current,
                vedana="pleasant"
                if current > 0.1
                else "unpleasant"
                if current < -0.1
                else "neutral",
                sanna="positive"
                if signal > 0
                else "negative"
                if signal < 0
                else "zero",
                sankhara=retained,
                vinnana=(current + signal) / 2,
                paticcasamuppada=[
                    ["prior", "retained"],
                    ["retained", "state"],
                    ["signal", "state"],
                    ["state", "care"],
                ],
                anicca=current - prior,
                dukkha=conflict,
                anatta=[retained, (1 - persistence) * signal],
                sati=conflict > 0.4,
                karuna=care,
                metta="support" if care > 0.1 else "respect",
                upekkha=current / (1 + conflict),
            )
        )
        prior = current
    return rows
