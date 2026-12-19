"""Attach the separate multilingual decoder and question signatures to Medium."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import torch

from backend.app.indic import Indic, signature, tokens
from training.cli import digest, save
from training.indic_daily import course

PARENT = "ac60dc5609480494f137b87cc4dd03825c3adaf646148559d1cffb3a45ea0aaa"


def export(base, core, out, flexible=False, extended=False, everyday=False):
    extended = extended or everyday
    if digest(base / "model.pt") != PARENT:
        raise ValueError("Expected v8 India")
    state = torch.load(base / "model.pt", map_location="cpu", weights_only=True)
    if digest(base / "tokenizer.json") != state["tokenizer"]:
        raise ValueError("Wrong tokenizer")
    bundle = torch.load(core / "indic.pt", map_location="cpu", weights_only=True)
    topics = []
    routes = {}
    for i, (key, domain, url, lang, questions, a, b) in enumerate(course(everyday)):
        topics.append((key, domain, url, lang))
        for q in questions:
            sig = signature(tokens(q))
            if not sig or routes.setdefault(lang, {}).setdefault(sig, i) != i:
                raise ValueError(q)
    bundle.update(topics=topics, routes=routes)
    if extended:
        from training.indic_practice import practice

        flexible = True
        bundle["practice"] = list(practice())
    if flexible:
        bundle["flexible"] = True
    if everyday:
        bundle["everyday"] = True
    engine = Indic(bundle)
    if extended:
        for j, pair in enumerate(practice().values()):
            for depth, target in enumerate(pair):
                if engine.reply(2 * (len(topics) + j) + depth) != target:
                    raise ValueError("Practice decoder mismatch")
    for i, (*_, questions, a, b) in enumerate(course(everyday)):
        for q in questions:
            result = engine.route(q, [], 0, "check")
            if not result or result[0] != 2 * i:
                raise ValueError(ascii(q))
        if engine.reply(2 * i) != a or engine.reply(2 * i + 1) != b:
            raise ValueError("Decoder/data mismatch")
    info = dict(
        parent=PARENT,
        languages=["en", "hi", "mix"],
        topics=len(set(t[0] for t in topics)),
        lesson_pairs=len(topics),
        prompts=sum(len(item[4]) for item in course(everyday)),
        parameters=bundle["parameters"],
        epochs=bundle["epochs"],
    )
    if flexible:
        info["routing"] = "flexible-v10"
    if extended:
        info.update(routing="practice-v11", practice_pairs=len(engine.practice))
    if everyday:
        info.update(routing="everyday-v12")
    state.update(indic=bundle, multilingual=info)
    out.mkdir(parents=True, exist_ok=False)
    copyfile(base / "tokenizer.json", out / "tokenizer.json")
    save(state, out / "model.pt")
    (out / "sha256").write_text(digest(out / "model.pt"))
    manifest = json.loads((base / "manifest.json").read_text())
    (out / "manifest.json").write_text(
        json.dumps(dict(**manifest, multilingual=info), indent=2)
    )
    print(info, digest(out / "model.pt")[:16])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--flexible", action="store_true")
    p.add_argument("--everyday", action="store_true")
    p.add_argument("--extended", action="store_true")
    for argument in ("base", "core", "out"):
        p.add_argument("--" + argument, type=Path, required=True)
    torch.set_num_threads(1)
    export(**vars(p.parse_args()))
