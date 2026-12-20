"""Bounded English corpus preparation. Keep human-reviewed training sources separate from tests."""

import json
import re
import sqlite3
import unicodedata
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from backend.app.v2_model import LABELS
from training.v2_train import STAGES, sha

WIKI_SHA = "93e6b4551c5d10aedb7b52b6f0065d1f60c3a38c7a3f209c83c75947705782fd"
SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]
BLOCK = re.compile(
    r"@|https?://|(?:\d[ .-]?){9}|<password>|\b(?:kill yourself|racial supremacy|api[_ -]?key)\b",
    re.I,
)


def normalized(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def grams(s):
    w = re.findall(r"\w+", s.casefold())
    return {" ".join(w[i : i + 8]) for i in range(len(w) - 7)}


def filter_text(rows, heldout=(), limit=10000):
    forbidden = set()
    for t in heldout:
        forbidden.update(grams(t))
        forbidden.add(normalized(t).casefold())
    seen = set()
    for raw in rows:
        t = normalized(raw)
        key = t.casefold()
        if not 30 <= len(t) <= 5000 or key in seen or BLOCK.search(t):
            continue
        if len(re.findall("[a-zA-Z]", t)) < len(t) * 0.55 or len(set(key.split())) < 5:
            continue
        if not re.search(
            r"\b(?:the|a|i|she|he|it|of|is|to|was|and|you|in|for|her)\b", key
        ):
            continue
        if key in forbidden or not grams(t).isdisjoint(forbidden):
            continue
        seen.add(key)
        yield t
        if len(seen) >= limit:
            break


def fit(rows, kind="bpe", vocab=16384):
    if kind == "bpe":
        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        trainer = trainers.BpeTrainer
        options = {}
    elif kind == "unigram":
        tok = Tokenizer(models.Unigram())
        trainer = trainers.UnigramTrainer
        options = dict(unk_token="<unk>")
    else:
        raise ValueError(kind)
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        rows,
        trainer=trainer(
            vocab_size=vocab,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=SPECIAL,
            show_progress=False,
            **options,
        ),
    )
    return tok


def quality(tok, rows):
    counts = Counter()
    for s in rows:
        counts.update(tok.encode(s).ids)
    n = sum(counts.values())
    return dict(
        vocab=tok.get_vocab_size(),
        unknown_fraction=counts[3] / n,
        used_fraction=len(counts) / tok.get_vocab_size(),
        bytes_per_token=sum(len(s.encode()) for s in rows) / n,
        tokens_per_doc=n / len(rows),
    )


def write(dest, tok, splits, meta):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    tok.save(str(dest / "tokenizer.json"))
    for name, arr in splits.items():
        if len(arr) == 0:
            raise ValueError("Empty split")
        np.save(dest / f"{name}.npy", arr)
    meta.update(
        vocab=tok.get_vocab_size(),
        version=1,
        unique=int(splits["train"][..., 1].sum()),
        targets={s: int(a[..., 1].sum()) for s, a in splits.items()},
        hashes={p.name: sha(p) for p in dest.iterdir() if p.is_file()},
    )
    (dest / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return meta


def pack(tok, rows):
    ids = [1]
    for s in rows:
        ids.extend(tok.encode(s).ids + [2])
    result = np.zeros((len(ids), 3), dtype=np.uint16)
    result[:, 0] = ids
    result[1:, 1] = 1
    return result


def prepare_wiki(raw, dest, heldout=(), limit=2500):
    """Use a bounded read-only sample of the verified existing Simple English snapshot."""
    raw = Path(raw)
    if not raw.is_file() or sha(raw) != WIKI_SHA:
        raise ValueError(
            "Expected the pinned 2023-11-01 articles.sqlite file. See docs/V2_COLAB.md"
        )
    if not 100 <= limit <= 25000:
        raise ValueError("Select between 100 and 25,000 documents")
    ids = {}

    def stream():
        with closing(
            sqlite3.connect(raw.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        ) as db:
            for page, body in db.execute(
                "SELECT id,body FROM articles ORDER BY id LIMIT ?", (limit * 5,)
            ):
                text = normalized(body.split(chr(10))[0])
                if len(text) < 150 or not text.endswith(".") or "may refer to" in text:
                    continue
                ids.setdefault(text, page)
                yield text

    rows = list(filter_text(stream(), heldout, limit))
    i, j = int(0.9 * len(rows)), int(0.95 * len(rows))
    splits = dict(train=rows[:i], validation=rows[i:j], test=rows[j:])
    tok = fit(splits["train"])
    metrics = {
        "bpe": quality(tok, splits["validation"]),
        "unigram": quality(fit(splits["train"], "unigram"), splits["validation"]),
    }
    return write(
        dest,
        tok,
        {k: pack(tok, v) for k, v in splits.items()},
        dict(
            stage="pretrain",
            name="Simple English Wikipedia contributors, 2023-11-01",
            license="https://creativecommons.org/licenses/by-sa/3.0/",
            article_url="https://simple.wikipedia.org/?curid={id}",
            article_ids={k: [ids[t] for t in v] for k, v in splits.items()},
            source="https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.simple",
            sha256=WIKI_SHA,
            download_bytes=156885218,
            index_bytes=raw.stat().st_size,
            method="Opening paragraphs, normalized and filtered, deduplicated, by article ID 90/5/5, byte BPE",
            metrics=metrics,
        ),
    )


def supervise(path, dest, tokenizer, stage, source, license, context=512, heldout=()):
    """Curated JSONL. Group repeated prompts into one split before integer weighting."""
    if stage not in STAGES[1:] or not source or not license:
        raise ValueError("Missing provenance")
    tok = Tokenizer.from_file(str(tokenizer))
    splits = {s: [] for s in ("train", "validation", "test")}
    seen = set()
    forbidden = set().union(*(grams(t) | {normalized(t).casefold()} for t in heldout))
    with open(path, encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            prompt, answer = [normalized(row[k]) for k in ("prompt", "answer")]
            key = prompt.casefold()
            if (
                not prompt
                or not answer
                or BLOCK.search(prompt + " " + answer)
                or key in seen
                or key in forbidden
                or not grams(prompt + " " + answer).isdisjoint(forbidden)
            ):
                continue
            seen.add(key)
            split = row["split"]
            p = [1] + tok.encode(prompt + "\n").ids
            a = tok.encode(answer).ids + [2]
            if len(p) + len(a) > context + 1:
                continue
            r = np.zeros((context + 1, 3), dtype=np.uint16)
            r[: len(p) + len(a), 0] = p + a
            r[len(p) : len(p) + len(a), 1] = 1
            if "evidence" in row:
                r[len(p) - 1, 2] = 9 + (
                    "supported",
                    "contradicted",
                    "insufficient",
                ).index(row["evidence"])
            elif "intensity" in row:
                intensity, sentiment = row["intensity"], row["sentiment"]
                if not 0 <= intensity <= 1 or not -1 <= sentiment <= 1:
                    raise ValueError("Invalid affect ratings")
                r[len(p) - 1, 2] = (
                    12 + round(intensity * 100) * 201 + round((sentiment + 1) * 100)
                )
            elif "emotion" in row:
                r[len(p) - 1, 2] = 1 + LABELS.index(row["emotion"])
            if stage == "emotion" and not r[:, 2].any():
                raise ValueError("Missing label")
            copies = int(row.get("weight", 1)) if split == "train" else 1
            if not 1 <= copies <= 8:
                raise ValueError("Invalid weight")
            splits[split].extend([r] * copies)
    arrays = {k: np.array(v) for k, v in splits.items()}
    rng = np.random.default_rng(115)
    rng.shuffle(arrays["train"])
    meta = write(
        dest,
        tok,
        arrays,
        dict(
            stage=stage,
            source=source,
            license=license,
            context=context,
            sha256=sha(path),
        ),
    )
    meta["unique"] = int(
        sum(r[:, 1].sum() for r in {r.tobytes(): r for r in splits["train"]}.values())
    )
    (Path(dest) / "manifest.json").write_text(json.dumps(meta, indent=2))
    return meta
