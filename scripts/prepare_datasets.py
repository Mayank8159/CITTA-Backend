"""Run from the repository root with python -m scripts.prepare_datasets."""

import argparse
import json
import random
import re
import shutil
import sqlite3
import urllib.request
from contextlib import closing
from pathlib import Path

from training.v2_data import (
    WIKI_SHA,
    filter_text,
    fit,
    normalized,
    pack,
    quality,
    write,
)
from training.v2_train import sha

TINY = "roneneldan/TinyStories"
WIKI = "wikimedia/wikipedia"
DHP = "buddhist"
CODE = "programming"
PREFIX = 1048576
TINY_SHA = "1c00f67921651ecf58c88044983fa9fe93ce4b3a372d2633bfc1d1de9dd3710a"
DHP_SHA = "f2d09ebf28af0bf87ae7be7635d485b142e6526cb2cc164ba01c74586ff547bb"
DHP_URL = "https://www.gutenberg.org/cache/epub/2017/pg2017.txt"


def stream_prefix(repo, cache):
    """Stream an exact byte range, resuming a partial file only with a valid Content-Range."""
    if (
        repo["status"] != "bounded_local"
        or repo["url"] != "https://huggingface.co/datasets/" + TINY
        or repo["training_split"] != "train"
    ):
        raise ValueError("Unapproved source")
    url = repo["url"] + "/resolve/" + repo["revision"] + "/TinyStories-train.txt"
    part = cache.with_suffix(".partial")
    if not cache.exists():
        start = part.stat().st_size if part.exists() else 0
        if start < PREFIX:
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={start}-{PREFIX - 1}"}
            )
            with urllib.request.urlopen(req, timeout=40) as r:
                if r.status != 206 or not r.headers["Content-Range"].startswith(
                    f"bytes {start}-"
                ):
                    raise ValueError("Range unavailable")
                with part.open("ab") as f:
                    while start < PREFIX:
                        block = r.read(min(65536, PREFIX - start))
                        if not block:
                            raise IOError("Incomplete response")
                        f.write(block)
                        start += len(block)
        if sha(part) != TINY_SHA:
            raise ValueError("Check source revision")
        part.rename(cache)
    if sha(cache) != TINY_SHA:
        raise ValueError("TinyStories prefix changed")
    for text in (
        cache.read_bytes().decode("utf8", errors="ignore").split("<|endoftext|>")[:-1]
    ):
        yield text


def gutenberg(path):
    if sha(path) != DHP_SHA:
        raise ValueError("Dhammapada edition changed")
    text = (
        path.read_text(encoding="utf8")
        .split("Chapter I. The Twin-Verses")[-1]
        .split("*** END")[0]
    )
    for p in re.split(r"\n\s*\n", text):
        if m := re.match(r"(\d+)\. (.+)", normalized(p)):
            yield int(m[1]), m[2]


def exercises():
    # Original, bounded Python patterns. No execution of generated source.
    for n in range(2, 122):
        values = list(range(1, n + 1))
        for expression, result, expected in [
            (f"sum(range(1, {n + 1}))", sum(values), n * (n + 1) // 2),
            (f"len(range(0, {n}, 2))", len(values[::2]), (n + 1) // 2),
            (f"max(range(1, {n + 1}))", max(values), n),
        ]:
            if result != expected:
                raise ValueError("Incorrect exercise")
            yield f"In Python the expression {expression} returns the integer {result}."


def mix(tok, groups, weights, budget):
    """Weighted fair scheduling by actual BPE cost. Never cycle an exhausted source."""
    pools = {k: iter(v) for k, v in groups.items() if weights.get(k, 0) > 0}
    counts = {k: 0 for k in pools}
    output = []
    while pools:
        key = min(pools, key=lambda k: counts[k] / weights[k])
        item = next(pools[key], None)
        if item is None:
            del pools[key]
            continue
        n = len(tok.encode(item).ids) + 1
        if sum(counts.values()) + n <= budget:
            counts[key] += n
            output.append(item)
    return output, counts


def prepare(
    dest,
    raw=Path("datasets/raw"),
    wiki=Path("runs/large-reference/articles.sqlite"),
    excluded=(),
    mixture=Path("configs/data_mixture.yaml"),
):
    cfg = json.loads(Path("configs/datasets.yaml").read_text())
    settings = json.loads(mixture.read_text())
    weights = settings["weights"]
    if (
        sum(weights.values()) != 100
        or min(weights.values()) < 0
        or not 0 < settings["token_budget"] <= 1000000
    ):
        raise ValueError("Invalid mixture")
    if shutil.disk_usage(".").free < 128 * 1024**2:
        raise OSError("Insufficient disk space")
    if sha(wiki) != WIKI_SHA or cfg[WIKI]["status"] != "bounded_local":
        raise ValueError("Unverified Wikipedia")
    pages = {}

    def intros():
        with closing(
            sqlite3.connect(wiki.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        ) as db:
            for i, body in db.execute(
                "SELECT id,body FROM articles ORDER BY id LIMIT 12500"
            ):
                text = normalized(body.split("\n")[0])
                if (
                    len(text) >= 150
                    and text.endswith(".")
                    and "may refer to" not in text
                ):
                    pages.setdefault(text, i)
                    yield text

    verses = {text: i for i, text in gutenberg(raw / "v2-dhp.txt")}
    groups = {
        WIKI: intros(),
        TINY: stream_prefix(cfg[TINY], raw / "v2-tiny-prefix.txt"),
        DHP: iter(verses),
        CODE: exercises(),
    }
    train = {}
    val = []
    test = []
    seen = set()
    rng = random.Random(115)
    for key, rows in groups.items():
        if not weights.get(key):
            continue
        clean = []
        for text in filter_text(rows, excluded, limit=2500):
            if text.casefold() in seen:
                continue
            seen.add(text.casefold())
            clean.append(text)
        if len(clean) < 20:
            raise ValueError("Insufficient records for " + key)
        rng.shuffle(clean)
        i, j = int(0.9 * len(clean)), int(0.95 * len(clean))
        train[key] = clean[:i]
        val.extend(clean[i:j])
        test.extend(clean[j:])
    examples = [s for rows in train.values() for s in rows]
    rng.shuffle(examples)
    tok = fit(examples)
    if tok.get_vocab_size() != 16384:
        raise ValueError("Need more eligible tokenizer data")
    metrics = {
        "byte_bpe": quality(tok, val),
        "byte_unigram": quality(fit(examples, "unigram"), val),
    }
    selected, counts = mix(tok, train, weights, settings["token_budget"])
    if not selected:
        raise ValueError("Empty corpus")
    data = dict(train=selected, validation=val, test=test)
    meta = dict(
        stage="pretrain",
        name="CITTA Large V2 bounded mixture",
        targets_requested=settings,
        by_source=counts,
        unavailable=[k for k in weights if weights[k] and k not in counts],
        metrics=metrics,
        sources={
            WIKI: dict(
                sha256=WIKI_SHA,
                revision=cfg[WIKI]["used_revision"],
                attribution="Simple English Wikipedia contributors",
                url="https://simple.wikipedia.org/?curid={id}",
                license="CC BY-SA 3.0",
                ids=[pages[s] for s in examples + val + test if s in pages],
            ),
            TINY: dict(
                sha256=TINY_SHA,
                revision=cfg[TINY]["revision"],
                license="CDLA-Sharing-1.0",
                url=cfg[TINY]["url"],
                bytes=PREFIX,
            ),
            DHP: dict(
                sha256=DHP_SHA,
                translator="F. Max Müller",
                canonical="Dhammapada",
                url=DHP_URL,
                license="public domain",
                verses=[verses[s] for s in examples + val + test if s in verses],
            ),
            CODE: dict(
                source="scripts.prepare_datasets.exercises", license="project original"
            ),
        },
        method="Bounded first paragraphs, stories, Python patterns and verses. Normalize, screen, deduplicate, shuffle, split 90/5/5 per source, fit on train only.",
    )
    return write(dest, tok, {k: pack(tok, v) for k, v in data.items()}, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=Path("runs/large-v2-mix-v1"))
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    args = parser.parse_args()
    heldout = [
        s for p in args.exclude for s in p.read_text(encoding="utf8").splitlines() if s
    ]
    result = prepare(args.dest, excluded=heldout)
    print(result["targets"], result["by_source"], result["metrics"])
