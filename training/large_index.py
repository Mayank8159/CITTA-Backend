"""Verify a pinned Simple English Wikipedia dump and build a local reading index."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from backend.app.library import title_key

REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
SHA256 = "31bded16768a47c286becd292079122f5d7d4397a17b87d4250a00ccd581e6f0"
URL = f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/{REVISION}/20231101.simple/train-00000-of-00001.parquet"
LICENSE = "https://creativecommons.org/licenses/by-sa/3.0/"


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(input, out):
    if checksum(input) != SHA256:
        raise ValueError("Unexpected Simple English Wikipedia snapshot")
    import duckdb

    out.mkdir(parents=True, exist_ok=False)
    db = out / "articles.sqlite"
    with (
        closing(sqlite3.connect(db)) as con,
        closing(duckdb.connect(config={"threads": 1, "memory_limit": "160MB"})) as raw,
    ):
        con.execute(
            "CREATE TABLE articles(id INTEGER PRIMARY KEY, title TEXT, key TEXT, body TEXT)"
        )
        rows = raw.execute(
            "SELECT id,title,substr(text,1,5000) FROM read_parquet(?)",
            [str(input.resolve())],
        )
        count = 0
        while chunk := rows.fetchmany(512):
            count += len(chunk)
            con.executemany(
                "INSERT INTO articles VALUES(?,?,?,?)",
                (
                    (int(i), title, title_key(title), body)
                    for i, title, body in chunk
                    if title and body
                ),
            )
        con.execute("CREATE INDEX by_title ON articles(key)")
        indexed = con.execute("SELECT count(*) FROM articles").fetchone()[0]
        con.commit()
    meta = dict(
        name="Simple English Wikipedia",
        snapshot="2023-11-01",
        attribution="Simple English Wikipedia contributors",
        source=URL,
        license=LICENSE,
        source_sha256=SHA256,
        source_bytes=input.stat().st_size,
        rows=count,
        indexed=indexed,
        index_bytes=db.stat().st_size,
        sha256=checksum(db),
        use="Local retrieval only. First 5000 characters per article. Credit authors and link the article and CC BY-SA license when showing excerpts.",
    )
    (out / "library.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    build(**vars(p.parse_args()))
