"""Build a local, attributed Wikipedia FTS index from the checked CITTA snapshot."""

import argparse
import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

SOURCE = Path("runs/large-reference/articles.sqlite")
INDEX = Path("runs/v3/knowledge.sqlite")


def build(source=SOURCE, dest=INDEX, compact=False):
    with source.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "93e6b4551c5d10aedb7b52b6f0065d1f60c3a38c7a3f209c83c75947705782fd"
        ):
            raise ValueError("Unknown reference file")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".building")
    if dest.exists() or temp.exists():
        raise FileExistsError("Choose a new output path")
    with (
        closing(
            sqlite3.connect(
                source.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
            )
        ) as src,
        closing(sqlite3.connect(temp)) as db,
    ):
        db.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(title, body, page UNINDEXED, part UNINDEXED)"
        )
        db.execute("CREATE VIRTUAL TABLE terms USING fts5vocab(docs,'row')")

        def rows():
            for page, title, body in src.execute(
                "select id,title,body from articles order by id"
            ):
                chunks = [x.strip() for x in body.splitlines() if len(x.strip()) >= 16]
                for i, chunk in enumerate(chunks[:1] if compact else chunks):
                    yield title, chunk, page, i

        db.executemany("insert into docs values (?,?,?,?)", rows())
        db.commit()
        print(db.execute("select count(*),count(distinct page) from docs").fetchone())
        db.execute("INSERT INTO docs(docs) VALUES('integrity-check')")
    temp.rename(dest)
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    build(
        dest=INDEX.with_name("compact.sqlite") if args.compact else INDEX,
        compact=args.compact,
    )
