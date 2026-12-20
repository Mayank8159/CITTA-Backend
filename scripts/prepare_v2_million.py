"""Stage the 1M continuation locally without changing any existing data or weights."""

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from tokenizers import Tokenizer

from scripts.prepare_datasets import TINY, WIKI, stream_prefix
from training.v2_data import filter_text, normalized, write
from training.v2_extend import extend


def documents(array, tokenizer):
    ids = array[:, 0]
    for part in np.split(ids, np.flatnonzero(ids == 2) + 1):
        if len(part):
            yield normalized(tokenizer.decode(part.tolist()))


def prepare(ten_million=False):
    base = Path("runs/large-v2-mix-v1")
    dest = Path("runs/large-v2-mix-1m")
    work = Path("runs/large-v2-wiki-additions-1m")
    if ten_million:
        base = dest
        dest = Path("runs/large-v2-mix-10m")
        work = Path("runs/large-v2-wiki-additions-10m")
    cfg = json.loads(Path("configs/datasets.yaml").read_text())
    old = json.loads((base / "manifest.json").read_text())
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    data = {s: np.load(base / f"{s}.npy") for s in ("train", "validation", "test")}
    seen = {t.casefold() for t in documents(data["train"], tok)}
    held = [t for split in ("validation", "test") for t in documents(data[split], tok)]
    stories = stream_prefix(cfg[TINY], Path("datasets/raw/v2-tiny-prefix.txt"))
    if ten_million:
        raw = Path("datasets/raw/v2-tiny-15mib.txt").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != "70ecb92f65efb2f9a40b9652bb60b2c1ebc38dbd7cce238ae1ba0e1fdee5dc90":
            raise ValueError("Unexpected TinyStories sample")
        skip = raw[:1048576].count(b"<|endoftext|>")
        stories = raw.decode("utf8", errors="ignore").split("<|endoftext|>")[skip:-1]
    extras = []
    remaining = 2_000_000 - old["by_source"][TINY]
    for s in filter_text(stories, held):
        if s.casefold() not in seen:
            tokens = tok.encode(s).ids + [2]
            if ten_million and len(tokens) > remaining:
                break
            remaining -= len(tokens)
            extras.append(tokens)
            seen.add(s.casefold())
    n = sum(map(len, extras))
    meta = extend(
        base,
        work,
        "runs/large-reference/articles.sqlite",
        (10_002_000 if ten_million else 1_002_000) - old["unique"] - n,
        held,
        ten_million=ten_million,
    )
    wiki = np.load(work / "train.npy")[len(data["train"]) :, 0]
    # Interleave whole documents without altering the parent prefix.
    blocks = [x for x in np.split(wiki, np.flatnonzero(wiki == 2) + 1) if len(x)]
    docs = [(i / len(blocks), b) for i, b in enumerate(blocks)]
    docs.extend(((i + 0.5) / len(extras), b) for i, b in enumerate(extras))
    ids = np.concatenate([b for _, b in sorted(docs, key=lambda x: x[0])])
    tail = np.zeros((len(ids), 3), dtype=np.uint16)
    tail[:, 0] = ids
    tail[:, 1] = 1
    data["train"] = np.concatenate([data["train"], tail])
    meta["by_source"][TINY] += n
    meta["method"] += (
        " Interleaved unused cached TinyStories and Wikipedia. Local held-out eight-word overlap filter."
    )
    meta["name"] = "CITTA Large V2 1M continuation"
    if ten_million:
        meta["name"] = "CITTA Large V2 10M continuation"
        meta["targets_requested"]["token_budget"] = 10_000_000
        meta["sources"][TINY].update(sha256=digest, bytes=len(raw))
    meta = write(dest, tok, data, meta)
    assert (
        meta["unique"] >= (10_000_000 if ten_million else 1_000_000)
        and sum(meta["by_source"].values()) == meta["unique"]
    )
    assert meta["parent_hashes"] == old["hashes"]
    for name in ("test.npy", "validation.npy", "tokenizer.json"):
        assert meta["hashes"][name] == old["hashes"][name]
    prefix = io.BytesIO()
    np.save(prefix, np.load(dest / "train.npy", mmap_mode="r")[: old["unique"] + 1])
    assert hashlib.sha256(prefix.getbuffer()).hexdigest() == old["hashes"]["train.npy"]
    with ZipFile(dest.with_suffix(".zip"), "x", compression=ZIP_DEFLATED) as z:
        for name in (*meta["hashes"], "manifest.json"):
            z.write(dest / name, name)
    print(
        meta["targets"],
        meta["by_source"],
        "added wiki targets",
        meta["by_source"][WIKI] - old["by_source"][WIKI],
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--ten-million", action="store_true")
    prepare(parser.parse_args().ten_million)
