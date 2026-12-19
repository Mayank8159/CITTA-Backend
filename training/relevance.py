"""Fit an auxiliary linear classifier using only original training questions."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from backend.app.inference import digest
from backend.app.relevance import features
from training.breadth_data import LESSONS, breadth_examples, teaching_material
from training.cli import save
from training.general_data import general_examples
from training.meaning_data import meaning_examples
from training.natural_data import natural_examples
from training.relevance_data import FACTS, examples, expanded_examples


def fit(rows, *, balanced=False):
    texts, labels = zip(*rows)
    vectorizer = TfidfVectorizer(analyzer=features, binary=True, lowercase=False)
    X = vectorizer.fit_transform(texts)
    strength = (
        {"alpha": 0.05} if "alpha" in LogisticRegression().get_params() else {"C": 20}
    )
    clf = LogisticRegression(
        **strength,
        class_weight="balanced" if balanced else None,
        max_iter=500,
        random_state=17,
    ).fit(X, labels)
    return dict(
        vocab={k: int(i) for k, i in vectorizer.vocabulary_.items()},
        idf=torch.tensor(vectorizer.idf_, dtype=torch.float32),
        coef=torch.tensor(clf.coef_, dtype=torch.float32),
        bias=torch.tensor(clf.intercept_, dtype=torch.float32),
        labels=clf.classes_.tolist(),
        min_gap=0.65,
        anchors={k: v[4] for k, v in FACTS.items()},
    )


def export(
    base,
    out,
    expanded=False,
    natural=False,
    general=False,
    meaning=False,
    breadth=False,
):
    if sum((expanded, natural, general, meaning, breadth)) > 1:
        raise ValueError("Choose one classifier version")
    meaning = meaning or breadth
    general = general or meaning
    natural = natural or general
    checksum = digest(base / "model.pt")
    if checksum != (base / "sha256").read_text().strip():
        raise ValueError("Parent checksum mismatch")
    state = torch.load(base / "model.pt", map_location="cpu", weights_only=True)
    if (
        not state.get("focused")
        or state["tokenizer"] != digest(base / "tokenizer.json")
        or ("router" in state and not natural)
    ):
        raise ValueError(
            "Expected a focused dialogue checkpoint and matching tokenizer"
        )
    if breadth:
        version, source, rows = 6, "breadth_data", breadth_examples()
    elif meaning:
        version, source, rows = 5, "meaning_data", meaning_examples()
    elif general:
        version, source, rows = 4, "general_data", general_examples()
    elif natural:
        version, source, rows = 3, "natural_data", natural_examples()
    elif expanded:
        version, source, rows = 2, "relevance_data", expanded_examples()
    else:
        version, source, rows = 1, "relevance_data", examples()
    router = fit(rows)
    if natural:
        router["natural_followups"] = True
    if general:
        router["extended_followups"] = True
    if meaning:
        router["contextual_routing"] = True
    if breadth:
        router["lessons"] = teaching_material()
        router["anchors"].update({name: f"explain {name}" for name in LESSONS})
    data = json.dumps(rows, ensure_ascii=False).encode()
    metadata = dict(
        parent=checksum,
        training_examples=len(rows),
        topics=len(router["labels"]),
        classifier_parameters=router["coef"].numel() + router["bias"].numel(),
        dataset_sha256=hashlib.sha256(data).hexdigest(),
    )
    state.update(router=router, relevance=metadata)
    manifest = json.loads((base / "manifest.json").read_text())
    manifest["relevance"] = dict(
        name=f"citta-intents-v{version}",
        source=f"training/{source}.py",
        synthetic=True,
        **metadata,
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "intents.json").write_bytes(data)
    copyfile(base / "tokenizer.json", out / "tokenizer.json")
    save(state, out / "model.pt")
    (out / "sha256").write_text(digest(out / "model.pt"))
    print(metadata)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("runs/focused"))
    p.add_argument("--out", type=Path, default=Path("runs/relevance"))
    version = p.add_mutually_exclusive_group()
    version.add_argument("--expanded", action="store_true")
    version.add_argument("--natural", action="store_true")
    version.add_argument("--general", action="store_true")
    version.add_argument("--meaning", action="store_true")
    version.add_argument("--breadth", action="store_true")
    export(**vars(p.parse_args()))
