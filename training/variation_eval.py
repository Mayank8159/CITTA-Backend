"""Verify v15 continuation and regeneration through isolated API sessions."""

import argparse
import json
from pathlib import Path

from backend.app import inference
from training.indic_daily import course
from training.indic_v14 import examples
from training.indic_v15 import more
from training.topic_eval import evaluate


def score(client, _):
    expected = dict(examples())
    expected.update(more())
    cases = []
    for key, _, _, lang, qs, _, detail in course(True):
        for style, cues in [
            (
                "gentle",
                {
                    "en": "I feel a bit down",
                    "hi": "मुझे थोड़ा डर लग रहा है",
                    "mix": "Main udaas hu",
                },
            ),
            (
                "upbeat",
                {
                    "en": "I am delighted today",
                    "hi": "मैं खुश हूँ",
                    "mix": "Main kaafi khush hu",
                },
            ),
        ]:
            if (key, style + "_more", lang) not in expected:
                continue
            prompt = cues[lang] + ". " + qs[0]
            sid = client.post("/sessions", json={}).raise_for_status().json()["id"]
            try:

                def ask(step, msg, variant=0):
                    data = dict(
                        session_id=sid,
                        message=msg,
                        previous_state={"step": step},
                        variant=variant,
                    )
                    r = (
                        client.post(
                            "/chat/regenerate" if variant else "/chat", json=data
                        )
                        .raise_for_status()
                        .json()
                    )
                    assert len(r["response_emotion"]) == 6
                    return r

                initial = ask(0, prompt)
                alt = ask(0, prompt, 1)
                second = ask(1, "Tell me more")
                third = ask(2, "another tip")
                ok = (
                    initial["response"] == expected[key, style, lang]
                    and alt["response"] == expected[key, style + "_more", lang]
                    and alt["response"] != initial["response"]
                    and second["response"] == detail
                    and third["response"] == initial["response"]
                    and (third["routing"] or {}).get("style_source") == "topic_followup"
                )
                cases.append(dict(topic=key, style=style, lang=lang, passed=ok))
            finally:
                client.delete("/sessions/" + sid).raise_for_status()
    passed = sum(c["passed"] for c in cases)
    print(passed, len(cases))
    return dict(
        version=inference.load()[2]["version"],
        passed=passed,
        total=len(cases),
        cases=cases,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(evaluate(args.folder, scorer=score), indent=2))
