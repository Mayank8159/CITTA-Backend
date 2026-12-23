"""Build the first private knowledge branch on the immutable 50M parent."""

import ast
import hashlib
import io
import json
import random
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import duckdb
import numpy as np
from tokenizers import Tokenizer

from scripts.build_v3_notebooks import notebook
from training.large_index import LICENSE, REVISION, SHA256, URL
from training.v2_data import filter_text
from training.v3.build_data import BASE, HELD, OUT, RAW, clean, grams, key
from training.v3.data import SPLITS, STAGES, TOKENIZER_SHA, digest, prepare
from training.v3.dialogue_probes import CASES

DEST = Path("runs/v3-knowledge-51m")
RAW_WIKI = RAW / "simple-20231101.parquet"
LIMITS = {"validation": 12000, "test": 12000, "train": 1000000}


def exclusions(tok):
    texts = HELD.read_text(encoding="utf-8-sig").splitlines()
    texts.extend(t for case in CASES for t in case)
    for line in (
        Path("evaluation/conversations/v3.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ):
        texts.extend(json.loads(line)["messages"])
    for folder in [BASE, *(OUT / s for s in STAGES)]:
        manifest = json.loads((folder / "manifest.json").read_text())
        for split in ("validation", "test"):
            file = folder / (split + ".npy")
            if digest(file) != manifest["hashes"][file.name]:
                raise ValueError(file)
            ids = np.load(file, allow_pickle=False)[..., 0]
            if ids.ndim == 1:
                texts.extend(
                    tok.decode(x.tolist())
                    for x in np.split(ids, np.flatnonzero(ids == 2) + 1)
                    if len(x)
                )
            else:
                for row in ids:
                    texts.extend(tok.decode(row.tolist()).splitlines())
    return {key(t) for t in texts}, set().union(*(grams(t) for t in texts))


def candidates(used):
    with duckdb.connect(config={"threads": 1, "memory_limit": "256MB"}) as db:
        query = db.execute(
            "SELECT id,substr(text,5001) FROM read_parquet(?) WHERE length(text)>5000",
            [str(RAW_WIKI)],
        )
        pages = []
        while batch := query.fetchmany(512):
            pages.extend(
                (int(i), body) for i, body in batch if int(i) not in used and body
            )
    pages.sort(key=lambda p: p[0])
    random.Random(3753).shuffle(pages)
    yield from pages


def build():
    meta = json.loads((BASE / "manifest.json").read_text())
    wiki = meta["sources"]["wikimedia/wikipedia"]
    if (
        digest(RAW_WIKI) != SHA256
        or wiki["revision"] != REVISION
        or digest(BASE / "tokenizer.json") != TOKENIZER_SHA
    ):
        raise ValueError("Source or tokenizer mismatch")
    initial = Path("runs/large-v2-mix-v1/manifest.json")
    used = set(json.loads(initial.read_text())["sources"]["wikimedia/wikipedia"]["ids"])
    if digest(BASE / "train.npy") != meta["hashes"]["train.npy"]:
        raise ValueError("V2 training array changed")
    prior = np.load(BASE / "train.npy", mmap_mode="r")[:, 0]
    fingerprints = set()
    start = 1
    for stop in np.flatnonzero(prior == 2):
        fingerprints.add(hashlib.sha256(prior[start:stop].tobytes()).digest())
        start = stop + 1
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    blocked, protected = exclusions(tok)
    seen = set()
    pages = iter(candidates(used))
    dest = DEST / "pretraining"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(BASE / "tokenizer.json", dest / "tokenizer.json")
    ids, counts, targets = {}, {}, {}
    for split, limit in LIMITS.items():
        docs = []
        ids[split] = []
        total = 0
        spans = set()
        for page, body in pages:
            if page in used:
                continue
            used.add(page)
            before_page = total
            for line in filter_text(body.splitlines()[1:]):
                if not 120 <= len(line) <= 1800 or not line.endswith((".", "!", "?")):
                    continue
                text = clean(line)
                k = key(text)
                signature = " ".join(k.split()[:18] + k.split()[-8:])
                if not text or k in blocked or signature in seen:
                    continue
                g = grams(text)
                if not g.isdisjoint(protected):
                    continue
                tokens = tok.encode(text).ids + [2]
                if len(tokens) > 512 or min(tokens) < 2:
                    continue
                if (
                    hashlib.sha256(
                        np.asarray(tokens[:-1], dtype=np.uint16).tobytes()
                    ).digest()
                    in fingerprints
                ):
                    continue
                if split != "train":
                    spans.update(g)
                docs.append(tokens)
                ids[split].append(page)
                seen.add(signature)
                total += len(tokens)
                if total >= limit or total - before_page >= (
                    1200 if split == "train" else 300
                ):
                    break
            if total >= limit:
                break
        if total < limit:
            raise ValueError(f"{split} short of target: {total}")
        protected.update(spans)
        data = np.zeros((total + 1, 3), dtype=np.uint16)
        data[0, 0] = 1
        data[1:, 0] = np.concatenate(docs)
        data[1:, 1] = 1
        np.save(dest / (split + ".npy"), data)
        targets[split] = total
        counts[split] = len(docs)
        print(split, total, len(docs), len(set(ids[split])), flush=True)
    manifest = dict(
        version=3,
        stage="pretraining",
        context=512,
        vocab=16384,
        unique=targets["train"],
        examples=counts,
        targets=targets,
        base_manifest=digest(BASE / "manifest.json"),
        initial_manifest=digest(initial),
        method="Full paragraphs after character 5000 only. Excluded original V2 split pages and exact V2 training documents, shuffled pages (3753), stop each page after reaching 1200 train or 300 held-out targets, normalized and screened paragraphs, deduplicated boundary signatures, group splits and eight-word holdout exclusions. Each page ID corresponds to one packed paragraph in order.",
        sources=[
            dict(
                attribution=wiki["attribution"],
                url=wiki["url"],
                snapshot=URL,
                license=LICENSE,
                revision=REVISION,
                sha256=SHA256,
                page_ids=ids,
            )
        ],
        hashes={
            f: digest(dest / f)
            for f in ["tokenizer.json", *(s + ".npy" for s in SPLITS)]
        },
    )
    (dest / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True), encoding="utf8"
    )
    prepare("pretraining", DEST, tok)
    return dest


def package(dest):
    buf = io.BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        for name in [
            "training/v2_train.py",
            "backend/app/v2_model.py",
            "training/v3/train.py",
            "training/v3/data.py",
            "training/v3/checkpoint.py",
            "runs/large-v2-mix-50m/validation.npy",
        ]:
            z.write(name)
        for config in Path("configs/v3").glob("*.yaml"):
            z.write(config)
        for file in (
            "manifest.json",
            "tokenizer.json",
            "train.npy",
            "validation.npy",
            "test.npy",
        ):
            z.write(dest / file, f"runs/v3-data/pretraining/{file}")
    nb = notebook(4, buf.getvalue())
    cells = nb["cells"]
    cells[0]["source"] = [
        "# CITTA V3 | Knowledge pretraining, 50M to 51M\nPrivate. Select a fresh free Colab GPU and Run All. Starts at V2 step 3054, saves under CITTA_V3_Knowledge_51M and leaves the chat branch intact. Requires at least 1.4 GB free on Drive. Repeating the completed run skips training.\n\nAdapted from Simple English Wikipedia contributors, 2023-11-01, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). See the embedded manifest for article IDs, source and modifications."
    ]
    cells[1]["source"] = ["STAGE='pretraining'\nADAM_8BIT=False\n"]
    setup = "".join(cells[2]["source"]).replace(
        "CITTA_Large_V3", "CITTA_V3_Knowledge_51M"
    )
    cells[2]["source"] = setup.splitlines(True)
    code = """if ready:
    from training.v3.checkpoint import ORIGINAL, read
    print("Checking parent or latest knowledge checkpoint...",flush=True)
    path,state=choose(root,STAGE)
    if state.get('stage') == STAGE:
        if state['parent'] != ORIGINAL or state['stage_start'] != 50000000:
            raise ValueError("Unexpected branch")
    elif state['step']!=3054 or state['processed']!=50000000:
        raise ValueError("Expected the 50M V2 checkpoint")
    folder=prepare(STAGE,repo/'runs/v3-data',state['tokenizer'])
    print("Verified",path.name,"starting at",state["processed"],flush=True)
    path=run(root,path,state,STAGE,folder,1000000,12,1000000,1.0,False)
    del state
    saved=read(path)
    print("Verified snapshot",path.name,"step",saved["step"],"processed",saved["processed"])
    print("Initial validation",saved["initial_validation"])
    print("Final validation",saved["history"][-1]["validation"])
    if saved["processed"] == 51000000:
        print("51M milestone complete. Review validation and retention before continuing.")
    else:
        print("Partial progress saved. Check Drive capacity before resuming.")
    del saved
"""
    cells[-1]["source"] = code.splitlines(True)
    for cell in cells[1:]:
        ast.parse("".join(cell["source"]))
    path = Path("runs/CITTA_V3_Knowledge_51M.ipynb")
    path.write_text(json.dumps(nb), encoding="utf8")
    print(path, path.stat().st_size)


if __name__ == "__main__":
    package(build())
