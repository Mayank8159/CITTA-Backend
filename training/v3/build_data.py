"""Offline V3 pilot compiler. Uses pinned, previously acquired training sources only."""

import hashlib
import html
import json
import random
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from training.v3.data import (
    SPLITS,
    STAGES,
    TOKENIZER_SHA,
    audit_tokenizer,
    digest,
    supervised,
)

BASE = Path("runs/large-v2-mix-50m")
OUT = Path("runs/v3-data")
RAW = Path("datasets/raw")
HELD = Path("configs/v3/heldout.txt")
SOURCES = {
    "TinyStories": (
        "v2-tiny-128mib.txt",
        "https://huggingface.co/datasets/roneneldan/TinyStories",
        "CDLA-Sharing-1.0",
        "d37cd3af93083e3504803f4f836755bfafb8b32cd046165f85ad91d6bdd2a1b5",
    ),
    "OpenAssistant": (
        "v2-oasst-train.parquet",
        "https://huggingface.co/datasets/OpenAssistant/oasst1",
        "Apache-2.0",
        "bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e",
    ),
    "GSM8K": (
        "v2-gsm-train.jsonl",
        "https://github.com/openai/grade-school-math",
        "MIT",
        "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    ),
    "CITTA arithmetic": (
        "training/v3/build_data.py",
        "project://training/v3/build_data.py",
        "project original",
        None,
    ),
}
REJECT = re.compile(
    r"@|https?://|www\.|(?:\d[ .-]?){9}|(?:secret|password|api[_ -]?key)\s*[:=]|\b(?:AKIA\w{16}|sk-\w{15,}|rape|porn|suicide|self.harm|fuck|nudes|ChatGPT|OpenAssistant)\b|<\||<(?:pad|bos|eos|unk)>|(.)(?:\1){9}",
    re.I,
)


def clean(raw):
    s = unicodedata.normalize("NFC", html.unescape(raw)).replace("\ufffd", "")
    s = re.sub(r"</?(?:div|br|a|p|b|li|strong|em|h[1-6])\b[^>]*>", " ", s, flags=re.I)
    s = "".join(
        c for c in s if c in "\n\t" or not unicodedata.category(c).startswith("C")
    ).strip()
    if not 3 <= len(s) <= 4500 or REJECT.search(s) or not any(c.isalpha() for c in s):
        return ""
    w = s.casefold().split()
    if len(w) > 20 and len(set(w)) / len(w) < 0.17:
        return ""
    return s


def key(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def grams(text):
    w = key(text).split()
    return {" ".join(w[i : i + 8]) for i in range(len(w) - 7)}


def split(group):
    v = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
    return "train" if v < 90 else "validation" if v < 95 else "test"


def story_rows():
    # Exclude all previous V2 documents by exact packed token identity.
    prior = set()
    for name in SPLITS:
        path = BASE / f"{name}.npy"
        if (
            digest(path)
            != json.loads((BASE / "manifest.json").read_text())["hashes"][path.name]
        ):
            raise ValueError("Bad parent data")
        ids = np.load(path, mmap_mode="r")[:, 0]
        start = 1
        for stop in np.flatnonzero(ids == 2):
            prior.add(hashlib.sha256(ids[start:stop].tobytes()).digest())
            start = stop + 1
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    with (RAW / SOURCES["TinyStories"][0]).open("rb") as f:
        f.seek(122 * 1024**2)
        for story in f.read().split(b"<|endoftext|>")[1:-1]:
            s = " ".join(story.decode("utf8").split())
            if len(s) < 180:
                continue
            if (
                hashlib.sha256(
                    np.asarray(tok.encode(s).ids, dtype=np.uint16).tobytes()
                ).digest()
                not in prior
            ):
                yield key(s), "TinyStories", "en", [s]


def openassistant():
    import duckdb

    with duckdb.connect(config={"threads": 1}) as db:
        cursor = db.execute(
            """WITH good AS (
        SELECT message_id,parent_id,message_tree_id,text,role,rank FROM read_parquet(?)
        WHERE lang='en' AND NOT deleted AND NOT synthetic AND model_name IS NULL
        AND review_result AND detoxify.toxicity < .1 AND length(text)<1800)
        SELECT q.message_tree_id,q.text,a.text,b.text,c.text FROM good q
        JOIN good a ON a.parent_id=q.message_id AND a.role='assistant' AND a.rank=0
        LEFT JOIN good b ON b.parent_id=a.message_id AND b.role='prompter'
        LEFT JOIN good c ON c.parent_id=b.message_id AND c.role='assistant' AND c.rank=0
        WHERE q.role='prompter' AND q.parent_id IS NULL
        QUALIFY row_number() over(partition by q.message_tree_id order by c.message_id nulls last,b.message_id)=1
        ORDER BY q.message_tree_id""",
            [str(RAW / SOURCES["OpenAssistant"][0])],
        )
        while batch := cursor.fetchmany(128):
            for group, q, a, b, c in batch:
                if c:
                    yield "conversation", group, "OpenAssistant", "en", [q, a, b, c]
                else:
                    yield "instruction", group, "OpenAssistant", "en", [q, a]


def math_rows():
    with (RAW / SOURCES["GSM8K"][0]).open(encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            if "####" in r["answer"]:
                yield (
                    key(r["question"]),
                    "GSM8K",
                    "en",
                    [
                        r["question"],
                        re.sub(r"<<[^>]*>>", "", r["answer"]).replace(
                            "####", "Answer:"
                        ),
                    ],
                )


def parallel():
    # Each translation family shares one group. No live user prompts are consumed.
    for i in range(180):
        a, b = 11 + i, 3 + i % 17
        verb, hi, roman = (
            ("add", "जोड़ें", "jodo") if i % 2 else ("multiply", "गुणा करें", "guna karo")
        )
        op, result = ("+", a + b) if i % 2 else ("×", a * b)
        expr = f"{a} {op} {b} = {result}"
        pairs = [
            (
                "en",
                f"Please {verb} {a} and {b}.",
                f"The calculation is {expr}.",
                "Could you repeat that in English?",
            ),
            (
                "hi",
                f"{a} और {b} को {hi}।",
                f"गणना इस प्रकार है। {expr}।",
                "इसे हिंदी में भी बता दो।",
            ),
            (
                "hinglish",
                f"{a} aur {b} ko {roman} please.",
                f"Iska jawab hai {expr}.",
                "Ab ise Hinglish mein bata do.",
            ),
        ]
        for j, (lang, q, answer, _) in enumerate(pairs):
            _, _, translated, request = pairs[(j + 1) % 3]
            yield (
                f"math-{i}",
                "CITTA arithmetic",
                lang,
                [q, answer, request, translated],
            )


def build():
    if digest(BASE / "tokenizer.json") != TOKENIZER_SHA:
        raise ValueError("Bad tokenizer")
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    sources = {}
    for name, (file, url, license, expected) in SOURCES.items():
        actual = digest(RAW / file if expected else file)
        if expected and expected != actual:
            raise ValueError(name)
        sources[name] = dict(
            name=name, url=url, license=license, revision="sha256:" + actual
        )
    held = HELD.read_text(encoding="utf-8-sig").splitlines()
    for split_name in ("validation", "test"):
        ids = np.load(BASE / f"{split_name}.npy")[:, 0]
        held.extend(
            tok.decode(x.tolist())
            for x in np.split(ids, np.flatnonzero(ids == 2) + 1)
            if len(x)
        )
    excluded = {key(x) for x in held}
    protected = set().union(*(grams(t) for t in held))
    seen = set()
    near = set()
    dialogs = defaultdict(list)
    for stage, *row in openassistant():
        dialogs[stage].append(row)
    for stage, rows in zip(
        STAGES,
        [story_rows(), dialogs["instruction"], dialogs["conversation"], parallel()],
        strict=True,
    ):
        records = defaultdict(list)
        stats = defaultdict(Counter)

        def consume(rows, cap):
            kept = 0
            for group, name, lang, texts in rows:
                texts = [clean(t) for t in texts]
                if not all(texts) or any(
                    key(t) in excluded or grams(t) & protected for t in texts
                ):
                    continue
                if (
                    lang == "en"
                    and sum(c.isascii() for c in texts[0]) < len(texts[0]) * 0.75
                ):
                    continue
                ident = key(texts[0])
                signature = " ".join(ident.split()[:20] + ident.split()[-10:])
                if not ident or ident in seen or signature in near:
                    continue
                if stage == "pretraining":
                    ids = tok.encode(texts[0]).ids + [2]
                    arr = np.zeros((len(ids), 3), np.uint16)
                    arr[:, 0] = ids
                    arr[:, 1] = 1
                else:
                    if len(texts[-1]) < 12:
                        continue
                    messages = [
                        dict(role="assistant" if i % 2 else "user", content=t)
                        for i, t in enumerate(texts)
                    ]
                    try:
                        arr = supervised(tok, messages)
                    except ValueError:
                        continue
                    if len(texts) > 2 and 2 not in arr[arr[:, 1] == 0, 0]:
                        continue
                seen.add(ident)
                near.add(signature)
                records[split(group)].append(arr)
                stats[name, lang].update(
                    examples=1,
                    tokens=int((arr[:, 0] != 0).sum()),
                    targets=int(arr[:, 1].sum()),
                )
                kept += 1
                if kept >= cap:
                    break

        consume(rows, 600 if stage == "pretraining" else 6500)
        if stage == "instruction":
            consume(math_rows(), max(1, 6000 - len(records["train"])))
        dest = OUT / stage
        dest.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(BASE / "tokenizer.json", dest / "tokenizer.json")
        counts = {}
        targets = {}
        for split_name in SPLITS:
            group = records[split_name]
            counts[split_name] = len(group)
            random.Random(115).shuffle(group)
            if stage == "pretraining":
                arr = np.concatenate([np.array([[1, 0, 0]], np.uint16), *group])
            else:
                # Interleave quartiles to avoid batches dominated by long answers.
                group.sort(key=lambda row: int(row[:, 1].sum()))
                chunks = [list(x) for x in np.array_split(np.arange(len(group)), 4)]
                for chunk in chunks:
                    random.Random(115).shuffle(chunk)
                arr = np.stack(
                    [group[c.pop()] for _ in range(len(group)) for c in chunks if c]
                )
            targets[split_name] = int(arr[..., 1].sum())
            np.save(dest / f"{split_name}.npy", arr)
        manifest = dict(
            version=3,
            stage=stage,
            context=512,
            vocab=16384,
            unique=targets["train"],
            examples=counts,
            targets=targets,
            processing_date=datetime.now(timezone.utc).date().isoformat(),
            method="NFC, PII and spam screen, exact and boundary duplicate filter, heldout prompt and 8-word overlap exclusion, group SHA256 split 90/5/5, seed 115",
            sources=[
                dict(**sources[n], language=language, **s)
                for (n, language), s in stats.items()
            ],
            hashes={f.name: digest(f) for f in dest.iterdir()},
            heldout_sha256=digest(HELD),
        )
        (dest / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf8"
        )
        print(stage, counts, targets, flush=True)
    (OUT / "tokenizer-audit.json").write_text(
        json.dumps(audit_tokenizer(tok), indent=2)
    )


if __name__ == "__main__":
    build()
