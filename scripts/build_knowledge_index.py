"""Build an incremental private CITTA FTS index from explicitly selected local text files."""

import argparse
import hashlib
import os
from pathlib import Path

from backend.app.v2_hybrid import index

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    token = os.environ["CITTA_INDEX_TOKEN"]
    if not token or token not in os.environ["CITTA_TOKENS"].split(","):
        raise ValueError("Choose a configured personal token")
    scope = hashlib.sha256(
        ("v2:" + hashlib.sha256(token.encode()).hexdigest()).encode()
    ).hexdigest()
    for path in args.files:
        if path.suffix not in (".txt", ".md") or path.stat().st_size > 50000:
            raise ValueError("Select small UTF-8 text documents")
        index(
            os.getenv("CITTA_V2_INDEX", "runs/v2-private"),
            scope,
            path.name,
            path.read_text(encoding="utf8"),
        )
