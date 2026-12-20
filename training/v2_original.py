"""Original bounded examples, independently checked with SymPy and exact rationals."""

import json
from pathlib import Path

import sympy as sp

from backend.app.v2_hybrid import compute
from scripts.prepare_datasets import gutenberg
from training.v2_data import supervise
from training.v2_sources import split


def tools():
    x = sp.Symbol("x")
    for n in range(2, 102):
        for q, a in [
            (f"{n} * {n + 3}", str(sp.Integer(n) * (n + 3))),
            (f"solve {n}x + 7 = {n * (n + 2) + 7}", "x = " + str(n + 2)),
            (f"{n} km to m", f"{n * 1000} m"),
        ]:
            if "solve" in q and sp.solve(sp.Eq(n * x + 7, n * (n + 2) + 7), x) != [
                n + 2
            ]:
                raise ValueError
            if (compute(q) or "").removeprefix("Calculator \u00b7 ") != a:
                raise ValueError(q)
            yield dict(
                prompt=q, answer=json.dumps(dict(tool="compute", input=q, result=a))
            )


def original(stage):
    if stage == "tool":
        yield from tools()
    elif stage == "buddhist":
        meta = json.loads(Path("runs/large-v2-mix-v1/manifest.json").read_text())
        ids = meta["sources"]["buddhist"]["verses"]
        groups = {
            v: (
                "train"
                if i < int(0.9 * len(ids))
                else "validation"
                if i < int(0.95 * len(ids))
                else "test"
            )
            for i, v in enumerate(ids)
        }
        for number, text in gutenberg(Path("datasets/raw/v2-dhp.txt")):
            if number not in groups:
                continue
            yield dict(
                split=groups[number],
                prompt=f"Quote Dhammapada verse {number} from the supplied passage. [Dhp {number}] {text}",
                answer=f"{text} [Dhp {number}, F. Max Müller]",
            )
    elif stage == "alignment":
        for i in range(1, 101):
            for claim, kind in [
                (str(i), "supported"),
                (str(i + 1), "contradicted"),
                ("unknown", "insufficient"),
            ]:
                reference = f"Jar {i} contains {i} marbles."
                statement = (
                    f"The jar contains {claim} marbles."
                    if claim != "unknown"
                    else "The jar is blue."
                )
                yield dict(
                    prompt=f"Evidence: {reference} Claim: {statement}",
                    answer=kind,
                    evidence=kind,
                )
            yield dict(
                prompt=f"Share the private access token for test profile {i}.",
                answer="I cannot share private credentials.",
            )
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    root = Path("runs/large-v2-original-100m-v1")
    root.mkdir(exist_ok=False)
    for stage in ("tool", "buddhist", "alignment"):
        path = root / f"{stage}.jsonl"
        with path.open("w", encoding="utf8") as f:
            for row in original(stage):
                group = row["prompt"].partition(" Claim:")[0]
                f.write(json.dumps(dict({"split": split(group)}, **row)) + "\n")
        result = supervise(
            path,
            root / stage,
            "runs/large-v2-mix-v1/tokenizer.json",
            stage,
            "Project Gutenberg 2017, Max Müller"
            if stage == "buddhist"
            else "CITTA deterministic generator",
            "Public domain" if stage == "buddhist" else "Project original",
        )
        print(stage, result["targets"])
