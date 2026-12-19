"""Deterministic operations on small, typed offline records for Medium v7."""

import re
from decimal import Decimal

from .knowledge import Answer
from .medium_records import (
    ANIMALS,
    ELEMENT_SOURCE,
    ELEMENTS,
    EVENTS,
    METRIC_SOURCE,
    PLACES,
)

ATOMS = {
    key.lower(): i
    for i, (symbol, name) in enumerate(ELEMENTS, 1)
    for key in (symbol, name)
}
ATOMS.update(aluminum=13, cesium=55, sulphur=16)
GROUP = {
    animal: group for group, animals in ANIMALS.items() for animal in animals.split()
}
PLURALS = {animal + "s": animal for animal in GROUP}
PLURALS.update(
    mice="mouse", butterflies="butterfly", ostriches="ostrich", goldfish="goldfish"
)

YEAR = {
    alias: (name, year)
    for name, (year, aliases) in EVENTS.items()
    for alias in aliases.split("|")
}
PLACE = {
    key.lower(): tuple(line.split("|"))
    for line in PLACES.splitlines()
    for key in line.split("|")[:2]
}

UNITS = {}
for dimension, unit, power, names in [
    ("length", "km", 3, "kilometer kilometre"),
    ("length", "m", 0, "meter metre"),
    ("length", "cm", -2, "centimeter centimetre"),
    ("length", "mm", -3, "millimeter millimetre"),
    ("mass", "kg", 3, "kilogram"),
    ("mass", "g", 0, "gram"),
    ("mass", "mg", -3, "milligram"),
    ("volume", "L", 0, "liter litre"),
    ("volume", "mL", -3, "milliliter millilitre"),
]:
    UNITS[unit.lower()] = (dimension, unit, power)
    for alias in names.split():
        UNITS[alias] = UNITS[alias + "s"] = UNITS[unit.lower()]


def metric(q):
    reverse = re.fullmatch(
        r"how many ([a-z]+) (?:are )?in ([0-9]{1,12}(?:\.[0-9]{1,9})?) *([a-z]+)", q
    )
    if reverse:
        q = f"{reverse[2]} {reverse[3]} to {reverse[1]}"
    match = re.fullmatch(
        r"(?:convert |what is )?([0-9]{1,12}(?:\.[0-9]{1,9})?) *([a-z]+) (?:to|in|into) ([a-z]+)",
        q,
    )
    if not match:
        return None
    amount, source, target = match.groups()
    if source not in UNITS or target not in UNITS:
        return None
    dimension, unit, power = UNITS[source]
    dest, symbol, other = UNITS[target]
    if dimension != dest:
        return Answer(
            "These units measure different quantities. Which units did you mean?",
            "clarification",
        )
    value = Decimal(amount).scaleb(power - other)
    return Answer(
        f"{amount} {unit} = {value.normalize():f} {symbol}.",
        "calculator",
        METRIC_SOURCE,
    )


def element(n):
    if 1 <= n <= len(ELEMENTS):
        symbol, name = ELEMENTS[n - 1]
        noun = "proton" if n == 1 else "protons"
        return Answer(
            f"{name} ({symbol}) has atomic number {n}. Its nucleus contains {n} {noun}.",
            "knowledge",
            ELEMENT_SOURCE,
            f"atom/{n}",
        )
    return None


def chemistry(q, prior):
    if q in {
        "what is its symbol",
        "what is its atomic number",
        "how many protons does it have",
        "what comes next",
        "what comes before it",
        "what comes after it",
    }:
        m = re.fullmatch(r"atom/([0-9]{1,3})", prior)
        if m:
            move = (
                1
                if q in {"what comes next", "what comes after it"}
                else -1
                if q == "what comes before it"
                else 0
            )
            return element(int(m[1]) + move)
    m = re.fullmatch(
        r"(?:what is |which is |name )?(?:the )?element (?:with atomic number |number )?([0-9]{1,3})|(?:what|which) element has (?:atomic number )?([0-9]{1,3})(?: protons)?",
        q,
    )
    if m:
        return element(int(m[1] or m[2]))
    m = re.fullmatch(
        r"(?:what is |give me |tell me )?(?:the )?(?:atomic number|chemical symbol|symbol) (?:of|for) ([a-z]+)|how many protons (?:does|are in) ([a-z]+)(?: have)?|(?:what|which) element (?:is|has the symbol) ([a-z]+)",
        q,
    )
    if m:
        return element(ATOMS.get(next(x for x in m.groups() if x), 0))
    m = re.fullmatch(
        r"(?:which (?:element )?has (?:more protons|a higher atomic number)|compare the atomic numbers of) ([a-z]+) (?:or|and) ([a-z]+)",
        q,
    )
    if m and m[1] in ATOMS and m[2] in ATOMS:
        a, b = sorted((ATOMS[m[1]], ATOMS[m[2]]))
        if a == b:
            return element(a)
        return Answer(
            f"{ELEMENTS[b - 1][1]} has {b} protons and {ELEMENTS[a - 1][1]} has {a}. The difference is {b - a}.",
            "knowledge",
            ELEMENT_SOURCE,
        )
    return None


def timeline(q):
    m = re.fullmatch(
        r"(?:which (?:came|happened) first|how many years (?:passed )?between) (.+?) (?:and|or) (.+)",
        q,
    )
    if not m:
        return None
    a, b = [YEAR.get(x.removeprefix("the ")) for x in m.groups()]
    if not a or not b or a == b:
        return None
    if a[1] == b[1]:
        return Answer(
            f"Both events occurred in {a[1]}. I only have the years, so I cannot tell which came first.",
            "knowledge",
        )
    early, late = sorted((a, b), key=lambda x: x[1])
    text = f"{early[0]} ({early[1]}) came before {late[0]} ({late[1]}). The calendar years differ by {late[1] - early[1]}."
    return Answer(text[0].upper() + text[1:], "knowledge")


def classification(q):
    m = re.fullmatch(r"is (?:a |an )?([a-z]+) (?:a |an )?([a-z]+)", q)
    if m and m[1] in GROUP and m[2] in ANIMALS:
        group = GROUP[m[1]]
        article = "an" if group[0] in "aeiou" else "a"
        return Answer(
            f"{'Yes' if group == m[2] else 'No'}. The {m[1]} is {article} {group}.",
            "knowledge",
        )
    m = re.fullmatch(
        r"are (?:a |an )?([a-z]+) and (?:a |an )?([a-z]+) (?:both )?([a-z]+)", q
    )
    if m:
        a, b, group = m.groups()
        a, b = PLURALS.get(a, a), PLURALS.get(b, b)
        if a not in GROUP or b not in GROUP:
            return None
        if group != "fish":
            group = group.removesuffix("s")
        if group in ANIMALS:
            result = "Yes" if GROUP[a] == GROUP[b] == group else "No"
            if GROUP[a] == GROUP[b]:
                label = GROUP[a] if GROUP[a] == "fish" else GROUP[a] + "s"
                return Answer(f"{result}. Both are {label}.", "knowledge")

            def describe(animal):
                label = GROUP[animal]
                article = "an" if label[0] in "aeiou" else "a"
                return f"the {animal} is {article} {label}"

            sentence = f"{describe(a)}, and {describe(b)}."
            return Answer(f"{result}. {sentence[0].upper()}{sentence[1:]}", "knowledge")
    return None


def geography(q, prior):
    # Leave existing decoder capital topics in charge of their follow-ups.
    m = re.fullmatch(r"(?:what is |name )?(?:the )?capital (?:city )?of (.+)", q)
    if m and m[1] in {
        "greece",
        "sweden",
        "norway",
        "poland",
        "peru",
        "colombia",
        "ghana",
        "nigeria",
        "ethiopia",
        "morocco",
    }:
        country, capital, continent = PLACE[m[1]]
        return Answer(
            f"{capital} is the capital of {country} in {continent}.",
            "knowledge",
            subject="place/" + m[1],
        )
    if q in {
        "what is its capital",
        "which continent is it in",
        "what country is it in",
    } and prior.startswith("place/"):
        key = prior[6:]
    else:
        m = re.fullmatch(
            r"(?:what|which) continent (?:is|are) (.+?) (?:in|on)|(?:where is|what country is) (.+?) located",
            q,
        )
        key = (m[1] or m[2]).removeprefix("the ") if m else None
    if key in PLACE:
        country, capital, continent = PLACE[key]
        return Answer(
            f"{capital} is the capital of {country} in {continent}.",
            "knowledge",
            subject=f"place/{key}",
        )
    m = re.fullmatch(r"(?:what are |name )?(?:the )?capitals of (.+?) and (.+)", q)
    if m:
        a, b = [PLACE.get(v.removeprefix("the ")) for v in m.groups()]
        if (
            a
            and b
            and a != b
            and all(
                v.removeprefix("the ") == place[0].lower()
                for v, place in zip(m.groups(), [a, b])
            )
        ):
            return Answer(
                f"{a[0]} has {a[1]} as its capital, and {b[0]} has {b[1]}.", "knowledge"
            )
    m = re.fullmatch(r"are (.+?) and (.+?) (?:in|on) the same continent", q)
    if m:
        a, b = [PLACE.get(v.removeprefix("the ")) for v in m.groups()]
        if a and b:
            if a[2] == b[2]:
                return Answer(f"Yes. Both are in {a[2]}.", "knowledge")
            return Answer(
                f"No. {a[0]} is in {a[2]} and {b[0]} is in {b[2]}.", "knowledge"
            )
    return None


def compose(message, records, step):
    if len(message) > 180:
        return None
    q = " ".join(message.casefold().replace("\u2019", "'").split()).rstrip("?.!")
    q = re.sub(r"^(?:please )?(?:(?:can|could) you )?(?:tell me )?", "", q).replace(
        ",", " "
    )
    q = " ".join(q.split()).replace("what's ", "what is ")
    # Preserve case distinctions for SI prefixes and two-letter element symbols.
    if re.search(r"(?<![A-Za-z])M(?:g|L|l|m)(?![A-Za-z])", message) and re.search(
        r"\d", message
    ):
        return Answer(
            "Please spell out the units to avoid confusing milli and mega.",
            "clarification",
        )
    if re.search(r"\b[A-Z]{2}\b", message) and any(
        term in q for term in ("proton", "element", "atomic number", "symbol")
    ):
        return Answer(
            "Please use the full element name or its correctly capitalized symbol.",
            "clarification",
        )
    last = next((r for r in records if r.get("kind") == "episodic"), {})
    prior = (last.get("subject") or "") if last.get("step") == step else ""
    return (
        metric(q)
        or chemistry(q, prior)
        or timeline(q)
        or classification(q)
        or geography(q, prior)
    )
