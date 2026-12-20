"""Stage a distinct 50M pretraining corpus from the checked local sources."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from tokenizers import Tokenizer

from scripts.prepare_v2_million import TINY, WIKI, documents
from training.v2_data import WIKI_SHA, filter_text, normalized, write
from training.v2_train import sha


def prepare():
    base = Path("runs/large-v2-mix-10m")
    dest = Path("runs/large-v2-mix-50m")
    wiki = Path("runs/large-reference/articles.sqlite")
    tiny = Path("datasets/raw/v2-tiny-128mib.txt")
    digest = sha(tiny)
    if (
        sha(wiki) != WIKI_SHA
        or digest != "d37cd3af93083e3504803f4f836755bfafb8b32cd046165f85ad91d6bdd2a1b5"
    ):
        raise ValueError("Source mismatch")
    meta = json.loads((base / "manifest.json").read_text())
    for name, expected in meta["hashes"].items():
        if sha(base / name) != expected:
            raise ValueError(name)
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    arrays = {
        k: np.load(base / f"{k}.npy", mmap_mode="r")
        for k in ("train", "validation", "test")
    }
    held = [t for k in ("validation", "test") for t in documents(arrays[k], tok)]
    seen = {t.casefold() for t in documents(arrays["train"], tok)}
    source = meta["sources"][WIKI]
    used = set(source["ids"])
    excluded = set(
        json.loads(Path("runs/large-v2-mix-v1/manifest.json").read_text())["sources"][
            WIKI
        ]["ids"]
    )
    page = None

    def rows(db):
        nonlocal page
        for page, body in db.execute("SELECT id,body FROM articles ORDER BY id"):
            if page in excluded:
                continue
            for line in body.splitlines()[int(page in used) :]:
                line = normalized(line)
                if len(line) >= 120 and line.endswith("."):
                    yield line

    def encode(items):
        for t in filter_text(items, held, limit=1_000_000):
            if t.casefold() not in seen:
                seen.add(t.casefold())
                yield np.asarray(tok.encode(t).ids + [2], dtype=np.uint16)

    def stories():
        buffer = b""
        with tiny.open("rb") as f:
            while chunk := f.read(1024**2):
                parts = (buffer + chunk).split(b"<|endoftext|>")
                buffer = parts.pop()
                for story in parts:
                    yield story.decode("utf8")

    story_iter = encode(stories())
    extra = {WIKI: [], TINY: []}
    needed = 50_000_000 - meta["unique"]

    def consume(name, items, limit):
        total = 0
        for ids in items:
            extra[name].append(ids)
            if name == WIKI:
                pages.add(page)
            total += len(ids)
            if total >= limit:
                break
        print(name, total, flush=True)
        meta["by_source"][name] += total
        return total

    pages = set()
    needed -= consume(TINY, story_iter, 10_000_000 - meta["by_source"][TINY])
    with closing(
        sqlite3.connect(wiki.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        needed -= consume(WIKI, encode(rows(db)), needed)
    if needed > 0:
        needed -= consume(TINY, story_iter, needed)
    if needed > 0:
        raise ValueError(f"Short by {needed} targets")
    source["extension_page_ids"] = sorted(pages)
    meta["sources"][TINY].update(sha256=digest, bytes=tiny.stat().st_size)
    meta["method"] += (
        " 50M appends unused stories and Wikipedia paragraphs, excluding original split pages and previously used leads. Seeded document shuffle."
    )
    meta["parent_hashes"] = meta.pop("hashes")
    meta["name"] = "CITTA Large V2 50M continuation"
    meta["targets_requested"]["token_budget"] = 50_000_000
    docs = extra[TINY] + extra[WIKI]
    np.random.default_rng(115).shuffle(docs)
    prefix = arrays["train"]
    train = np.zeros((50_000_001 - needed, 3), dtype=np.uint16)
    train[: len(prefix)] = prefix
    train[len(prefix) :, 0] = np.concatenate(docs)
    train[len(prefix) :, 1] = 1
    arrays["train"] = train
    meta = write(dest, tok, arrays, meta)
    assert meta["unique"] == sum(meta["by_source"].values()) >= 50_000_000
    for k in ("validation.npy", "test.npy", "tokenizer.json"):
        assert meta["hashes"][k] == meta["parent_hashes"][k]
    with ZipFile(
        dest.with_suffix(".zip"), "x", compression=ZIP_DEFLATED, compresslevel=2
    ) as z:
        for name in (*meta["hashes"], "manifest.json"):
            z.write(dest / name, name)
    print(meta["by_source"], sha(dest.with_suffix(".zip")))


if __name__ == "__main__":
    prepare()
