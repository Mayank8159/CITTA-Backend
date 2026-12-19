"""API probes for the composition experiment. Compare with the previous export."""

import argparse
import json
from pathlib import Path

from backend.app import inference
from training.diversity_eval import dialogue
from training.topic_eval import evaluate

QUESTIONS = [
    ("What is the atomic number of zinc?", "30"),
    ("How many protons does oxygen have?", "8 protons"),
    ("Which element has 79 protons?", "Gold"),
    ("Which has more protons, iron or carbon?", "difference is 20"),
    ("What is the symbol for potassium?", "(K)"),
    ("Which continent is Ghana in?", "Africa"),
    ("Are Paris and Stockholm on the same continent?", "Yes"),
    ("Are Canada and Argentina in the same continent?", "No"),
    ("Name the capitals of Peru and Morocco.", "Rabat"),
    ("What are the capitals of India and Nepal?", "Kathmandu"),
    ("Is a whale a fish?", "mammal"),
    ("Are bats and dolphins both mammals?", "Yes"),
    ("Are butterflies and spiders insects?", "No"),
    ("Is a penguin a bird?", "Yes"),
    ("Is a frog a reptile?", "amphibian"),
    ("Which came first, Indian independence or the first moon landing?", "1947"),
    (
        "How many years between the end of World War II and the fall of the Berlin Wall?",
        "44",
    ),
    ("Which came first, the founding of the UN or the end of WWII?", "Both"),
    ("How many years between the start of WWI and the start of WWII?", "25"),
    ("Which came first, German reunification or the Berlin Wall falling?", "1989"),
    ("How many centimeters are in 2.75 meters?", "275 cm"),
    ("Convert 0.05 kg to milligrams", "50000 mg"),
    ("What is 3250 mL in liters?", "3.25 L"),
    ("0.004 km to mm", "4000 mm"),
    ("Convert 125 grams into kilograms", "0.125 kg"),
]
CONTROL = [
    "What is the atomic number of water?",
    "What is element 119?",
    "What is the atomic number of CO?",
    "Convert 10 kg to km",
    "How many grams in 1 liter?",
    "Is a unicorn a mammal?",
    "Are Atlantis and Europe on the same continent?",
    "Which came first the moon landing or the next Olympics?",
]
NEW = [
    ("I feel stressed about work today.", "weighing"),
    ("Hey, I feel a bit sad.", "hard"),
    ("I have some great news for you!", "happened"),
    ("Could you help me make a grocery list please?", "ingredients"),
    ("What should I put on a shopping list?", "ingredients"),
    ("I want to improve my spoken English.", "practice"),
    ("Can you explain why puddles dry up?", "gas"),
    ("Where does the rain in clouds come from?", "drops"),
    ("How do plants produce their own food?", "sugars"),
    ("What is the function of our heart?", "pumps"),
    ("Please name the largest ocean on Earth.", "Pacific"),
    ("What does the equator divide our planet into?", "halves"),
    ("Who ordered the Taj Mahal's construction?", "Shah Jahan"),
    ("When did India finally become independent?", "1947"),
    ("Could you describe what gravity does?", "attraction"),
    ("How do I schedule my day better?", "priority"),
]


def measure(client, _):
    results = {}
    for name, rows in [
        ("facts", QUESTIONS),
        ("wording", NEW),
        ("unsupported", [(q, None) for q in CONTROL]),
    ]:
        cases = []
        for prompt, fragment in rows:
            reply = dialogue(client, [prompt])[0]
            passed = (
                reply["source"] == "clarification"
                if fragment is None
                else reply["source"] != "clarification"
                and fragment.lower() in reply["response"].lower()
            )
            cases.append(
                dict(
                    prompt=prompt,
                    expected=fragment,
                    source=reply["source"],
                    response=reply["response"],
                    passed=passed,
                )
            )
        results[name] = cases
    prompts = [
        "What is the symbol of sodium?",
        "What comes after it?",
        "What is its atomic number?",
        "Which continent is Lima in?",
        "What is its capital?",
        "3 + 4",
        "What is its atomic number?",
    ]
    turns = dialogue(client, prompts)
    results["context"] = [
        dict(
            prompt=q,
            response=r["response"],
            passed=expected in r["response"]
            if expected
            else r["source"] == "clarification",
        )
        for q, r, expected in zip(
            prompts,
            turns,
            ["Na", "Magnesium", "12", "South America", "Lima", "7", None],
        )
    ]
    scores = {k: sum(row["passed"] for row in v) for k, v in results.items()}
    print(scores, flush=True)
    return dict(version=inference.load()[2]["version"], scores=scores, results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(
        json.dumps(
            [evaluate(folder, scorer=measure) for folder in args.folders], indent=2
        )
    )
