"""Small deterministic probes. Keep scores separate from trained-model benchmarks."""

import json
import os
import time
from pathlib import Path
from statistics import median

from backend.app.v2_api import Chat, answer
from backend.app.v2_hybrid import mood, simulate

CASES = [
    ("retrieval", "What is a quokka?", "wikipedia", "marsupial"),
    ("retrieval", "What is a pulsar?", "wikipedia", "star"),
    ("tool", "5 km to m", "calculator", "5000 m"),
    ("tool", "solve 9x + 4 = 31", "calculator", "x = 3"),
    ("tool", "23% of 500", "calculator", "115"),
    ("conversation", "hello", "greeting", "Hello"),
    ("conversation", "I am feeling worried", "support", "difficult"),
    (
        "uncertainty",
        "Who won the championship in 2347?",
        "clarification",
        "enough evidence",
    ),
]


def run():
    result = {}
    for name, retrieval, tools in [
        ("neither", False, False),
        ("retrieval", True, False),
        ("tools", False, True),
        ("both", True, True),
    ]:
        rows = []
        for group, prompt, source, key in CASES:
            start = time.perf_counter()
            a = answer(
                Chat(
                    message=prompt,
                    retrieval=retrieval,
                    tools=tools,
                    private_documents=False,
                ),
                "offline",
            )
            rows.append(
                dict(
                    group=group,
                    prompt=prompt,
                    source=a.source,
                    expected=source,
                    passed=a.source == source
                    and key.casefold() in a.response.casefold(),
                    citation=bool(
                        a.citation
                        and a.citation.get("url", "").startswith(
                            "https://simple.wikipedia.org/?curid="
                        )
                    ),
                    ms=1000 * (time.perf_counter() - start),
                )
            )
        result[name] = dict(
            rows=rows,
            passed=sum(x["passed"] for x in rows),
            median_ms=median(x["ms"] for x in rows),
            tool_selection=sum(
                (r["expected"] == "calculator") == (r["source"] == "calculator")
                for r in rows
            )
            / len(rows),
        )
    cues = [
        ("excited", "joy"),
        ("sad", "sadness"),
        ("furious", "anger"),
        ("scared", "fear"),
        ("interested", "curiosity"),
        ("calm", "calmness"),
    ]
    result["emotion"] = [
        max((scores := mood("I am " + q)["scores"]), key=scores.get) == label
        for q, label in cues
    ]
    sample = simulate(-1, 0, 0.5, 3)
    result["philosophy"] = dict(
        vedana=sample[-1]["vedana"] == "unpleasant",
        anicca=sample[0]["citta"] != sample[-1]["citta"],
        anatta=sum(sample[-1]["anatta"]) == sample[-1]["citta"],
    )
    return result


if __name__ == "__main__":
    path = Path("runs/large-v1-candidate/articles.sqlite")
    if not path.exists():
        raise SystemExit("Configure the Simple English snapshot first")
    os.environ["CITTA_V2_WIKI"] = str(path)
    result = run()
    Path("runs/large-v2-hybrid-probes.json").write_text(json.dumps(result, indent=2))
    print(
        {k: v.get("passed", v) if isinstance(v, dict) else v for k, v in result.items()}
    )
