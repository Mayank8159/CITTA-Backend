"""Local answer checks for tools, phrasing variation and unsupported questions."""

import json
from pathlib import Path

from backend.app.inference import cognitive, load, respond

# Expected keywords are a narrow automatic check, not a human quality judgment.
cases = [
    ("arithmetic", "Calculate (11 + 9) / 4", "calculator", "· 5"),
    ("arithmetic", "What is 1.5 * (8 - 2)?", "calculator", "· 9"),
    ("arithmetic", "-14 / (3 + 4)", "calculator", "· -2"),
    ("arithmetic", "What is six times seven?", "calculator", "· 42"),
    ("facts", "Which planet comes before Mars?", "knowledge", "Earth"),
    ("facts", "How many planets lie between Venus and Jupiter?", "knowledge", "(2)"),
    ("facts", "What planets are ice giants?", "knowledge", "Uranus and Neptune"),
    (
        "facts",
        "Which planet is closer to the Sun, Earth or Saturn?",
        "knowledge",
        "Earth",
    ),
    ("facts", "What is the solar wind?", "knowledge", "charged particles"),
    ("facts", "Which world orbits immediately outside Earth?", "knowledge", "Mars"),
    ("recall", "Recall my physics exam venue", "memory", "Hall B"),
    ("recall", "What did I save about my physics test location?", "memory", "Hall B"),
    ("recall", "Find my note about the trip deadline", "memory", "Monday"),
    ("recall", "Where is my physics test being held?", "memory", "Hall B"),
]
records = [
    dict(
        id="one",
        kind="semantic",
        title="Physics test",
        description="Hall B",
        tags=["location"],
    ),
    dict(
        id="two", kind="semantic", title="Trip deadline", description="Monday", tags=[]
    ),
    dict(
        id="three",
        kind="semantic",
        title="Music exam",
        description="Room 16",
        tags=["venue"],
    ),
]


def run():
    rows = []
    for group, q, source, keyword in cases:
        reply, _ = respond(
            q, cognitive(), [], records if group == "recall" else [], 0.65, 0
        )
        rows.append(
            dict(
                group=group,
                question=q,
                source=reply["source"],
                answer=reply["response"],
                passed=reply["source"] == source and keyword in reply["response"],
            )
        )
    report = dict(
        version=load()[2]["version"],
        passed=sum(r["passed"] for r in rows),
        total=len(rows),
        rows=rows,
    )
    Path("docs/results/knowledge-probes.json").write_text(json.dumps(report, indent=2))
    print(report["passed"], "/", report["total"])
    for row in rows:
        if not row["passed"]:
            print(row)


if __name__ == "__main__":
    run()
