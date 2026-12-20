"""Extend the packed training prefix while preserving the tokenizer and held-out files."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from training.v2_data import WIKI_SHA, filter_text, normalized, write
from training.v2_train import sha


def extend(base, dest, wiki, additional, heldout=(), *, ten_million=False):
    base = Path(base)
    meta = json.loads((base / "manifest.json").read_text())
    if (
        not 1 <= additional <= (9_000_000 if ten_million else 2_000_000)
        or meta["stage"] != "pretrain"
        or sha(wiki) != WIKI_SHA
    ):
        raise ValueError("Invalid extension")
    for k, digest in meta["hashes"].items():
        if sha(base / k) != digest:
            raise ValueError("Changed base data")
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    arrays = {
        s: np.load(base / f"{s}.npy", mmap_mode="r")
        for s in ("train", "validation", "test")
    }

    def key(text):
        return hashlib.sha256(normalized(text).casefold().encode()).digest()

    seen = set()
    for arr in arrays.values():
        for part in np.split(arr[:, 0], np.flatnonzero(arr[:, 0] == 2) + 1):
            if len(part):
                seen.add(key(tok.decode(part.tolist())))
    source = meta["sources"]["wikimedia/wikipedia"]
    used = set(source["ids"])
    ids = []
    added = []
    with closing(
        sqlite3.connect(
            Path(wiki).resolve().as_uri() + "?mode=ro&immutable=1", uri=True
        )
    ) as db:

        def rows():
            for page, body in db.execute("SELECT id,body FROM articles ORDER BY id"):
                if page in used:
                    continue
                text = normalized(body.split(chr(10))[0])
                if len(text) < 150 or not text.endswith(".") or key(text) in seen:
                    continue
                ids.append(page)
                yield text

        for text in filter_text(
            rows(), heldout, limit=241787 if ten_million else 50000
        ):
            tokens = tok.encode(text).ids + [2]
            if len(added) + len(tokens) > additional:
                break
            added.extend(tokens)
            source["ids"].append(ids[-1])
    if not added:
        raise ValueError("No eligible extension")
    new = np.zeros((len(added), 3), dtype=np.uint16)
    new[:, 0] = added
    new[:, 1] = 1
    arrays["train"] = np.concatenate([arrays["train"], new])
    meta["parent_hashes"] = meta.pop("hashes")
    meta["by_source"]["wikimedia/wikipedia"] += len(new)
    meta["method"] += (
        " Appended reviewed snapshot introductions without changing tokenizer or validation/test."
    )
    return write(dest, tok, arrays, meta)
