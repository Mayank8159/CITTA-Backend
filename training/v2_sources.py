"""Prepare bounded V2 supervised samples from verified training splits only."""

import hashlib
import json
import re
from pathlib import Path

from training.v2_data import supervise
from training.v2_train import sha

SOURCES = {
    "instruction": (
        "v2-oasst-train.parquet",
        "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/data/train-00000-of-00001-b42a775f407cee45.parquet",
        "Apache-2.0",
        "bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e",
    ),
    "emotion": (
        "v2-goemotions-train.tsv",
        "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/train.tsv",
        "Apache-2.0",
        "1c254a142be5c00e80d819b9ae1bbd36d94b2eeb8f4b1271846508d57e57d9c5",
    ),
    "retrieval": (
        "v2-squad-train.json",
        "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json",
        "CC-BY-SA-4.0",
        "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002",
    ),
    "tool": (
        "v2-gsm-train.jsonl",
        "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
        "MIT",
        "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    ),
}
EMOTIONS = {
    2: "anger",
    7: "curiosity",
    14: "fear",
    17: "joy",
    25: "sadness",
    26: "surprise",
    27: "neutral",
}


def split(group):
    n = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
    return "test" if n >= 95 else "validation" if n >= 90 else "train"


def samples(stage, path):
    if stage == "instruction":
        import duckdb

        with duckdb.connect(config={"threads": 1}) as db:
            rows = db.execute(
                """WITH good AS (
                SELECT message_id,parent_id,message_tree_id,text,role,rank FROM read_parquet(?)
                WHERE lang='en' AND NOT deleted AND NOT synthetic AND model_name IS NULL
                AND review_result AND detoxify.toxicity < .1 AND length(text)<1400)
                SELECT q.message_tree_id,q.text,a.text FROM good q JOIN good a ON a.parent_id=q.message_id
                WHERE q.role='prompter' AND q.parent_id IS NULL AND a.role='assistant' AND a.rank=0
                ORDER BY q.message_id LIMIT 4000""",
                [str(path)],
            )
            while batch := rows.fetchmany(64):
                for group, q, a in batch:
                    yield group, dict(prompt=q, answer=a)
    elif stage == "retrieval":
        with path.open(encoding="utf8") as f:
            articles = json.load(f)["data"]
        for article in articles:
            for p in article["paragraphs"]:
                evidence = p["context"]
                for qa in p["qas"][:3]:
                    answers = qa["answers"]
                    if not answers and not qa["is_impossible"]:
                        continue
                    text = answers[0]["text"] if answers else ""
                    if text and text not in evidence:
                        continue
                    yield (
                        evidence,
                        dict(
                            evidence="supported" if text else "insufficient",
                            prompt="[1] " + evidence + " Question: " + qa["question"],
                            answer=text + " [1]" if text else "Insufficient evidence.",
                        ),
                    )
    else:
        with path.open(encoding="utf8") as f:
            for line in f:
                if stage == "emotion":
                    q, labels, _ = line.rstrip("\n").split("\t")
                    if not labels.isdigit() or int(labels) not in EMOTIONS:
                        continue
                    tone = EMOTIONS[int(labels)]
                    yield q, dict(prompt=q, answer=tone, emotion=tone)
                else:
                    row = json.loads(line)
                    q = row["question"]
                    # Preserve human-written reasoning. Never evaluate embedded expressions as code.
                    answer = row["answer"]
                    if "####" not in answer:
                        continue
                    yield q, dict(prompt=q, answer=answer)


def prepare(stage, raw, tokenizer, root, limit=1000, heldout=()):
    name, url, license, digest = SOURCES[stage]
    path = Path(raw) / name
    if sha(path) != digest:
        raise ValueError("Unverified " + name)
    dest = Path(root) / stage
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    curated = dest.with_suffix(".jsonl")
    with curated.open("x", encoding="utf8") as f:
        for i, (group, row) in enumerate(samples(stage, path)):
            if i >= limit:
                break
            if re.search(
                r"\b(?:rape|porn|suicide|self.harm|fuck|bitch|nudes|slut)\b",
                row["prompt"] + " " + row["answer"],
                re.I,
            ):
                continue
            f.write(json.dumps(dict(**row, split=split(group))) + "\n")
    meta = supervise(curated, dest, tokenizer, stage, url, license, heldout=heldout)
    meta.update(
        download_bytes=path.stat().st_size,
        raw_sha256=digest,
        name=name,
        limit=limit,
        method="V2 English training split subset. Group-hash split, deduplication, screening and masked answer targets. Review before training.",
    )
    (dest / "manifest.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    for stage in SOURCES:
        print(
            stage,
            prepare(
                stage,
                "datasets/raw",
                "runs/large-v2-mix-v1/tokenizer.json",
                "runs/large-v2-supervision-100m",
            )["targets"],
            flush=True,
        )
