"""Continue Medium on varied openings while replaying second turns."""

import argparse
import json
import random
from pathlib import Path
from shutil import copyfile

import torch
from tokenizers import Tokenizer

from backend.app.model import MindMomentEngine
from training.cli import digest, save
from training.multiturn import loss, tensors

PARENT = "1511adf87910f2a979e8962089798278ca4d28a4929a7fe9dfd8068288782e7d"

NEW = """
science|what is inertia;explain inertia;what makes objects resist changes in motion|Inertia is the tendency of an object to resist changes in its motion.|A rolling ball keeps moving until forces such as friction slow it down.
science|what is density;define density;what does density measure|Density is mass divided by volume.|Equal volumes of iron and wood have different masses.
science|what is a mixture;explain mixtures;what are mixtures|A mixture combines substances without chemically bonding them together.|Salt water is a mixture of salt and water.
biology|what are roots for;what do plant roots do;why do plants need roots|Roots anchor plants and take up water and minerals.|Some roots also store food, as in carrots.
biology|what is a seed;what are seeds;explain seeds|A seed contains a young plant and a protective coat.|A bean can sprout when it has water, oxygen and suitable warmth.
biology|what are mammals;define mammal;what is a mammal|Mammals are animals that have hair at some stage and feed their young milk.|Whales are mammals even though they live in water.
geography|what is a glacier;what are glaciers;how do glaciers form|A glacier is a moving mass of ice formed from compacted snow.|As it moves it can carve valleys into rock.
geography|what is a river delta;what are river deltas;how do deltas form|A delta forms when a river drops sediment near its mouth.|The Nile has a large delta by the Mediterranean Sea.
geography|what is latitude;what does latitude measure;explain latitude|Latitude measures how far north or south a place is from the equator in degrees.|The equator is at zero degrees latitude.
history|who was the first president of india;name the first president of india;who was india's first president|Rajendra Prasad was the first president of India.|He took office when India became a republic in 1950.
history|when was the united nations founded;when was the un formed;what year did the un begin|The United Nations was founded in 1945.|Its Charter came into force on 24 October that year.
daily|how do i plan a week;help me plan my week;how do i make a weekly schedule|Mark fixed events first, then block time for priorities and rest.|Leave some time free for unexpected tasks.
daily|how do i take notes;how can i take better notes;give me note taking tips|Write the main idea in your own words and add one example.|Turn each heading into a question for later review.
daily|how do i start a hobby;help me pick a hobby;how do i choose a hobby|Pick something that fits your time and try a small project first.|Try sketching one object with a pencil you already have.
chat|i am proud of myself;i feel proud;i achieved something|That sounds worth celebrating. What did you accomplish?|What helped you get there?
chat|i had a busy day;today was hectic;what a busy day|That sounds like a full day. Want to tell me about it?|What took up most of your time?
""".strip()

MORE = {
    "i am tired": ["i feel tired today", "i am so tired tonight"],
    "how do i organize my files": [
        "how do i sort files",
        "i want to arrange my documents",
    ],
    "how do i learn a new language": [
        "ways to get better at english",
        "how to practice english",
    ],
    "why do we have day and night": [
        "how do night and day happen",
        "why does day turn into night",
    ],
    "why do we have bones": ["what do bones do", "why are bones important"],
    "how do fish breathe": [
        "how fish breathe underwater",
        "how can fish breathe in water",
    ],
    "when did the french revolution begin": [
        "the start of the french revolution",
        "what year did the french revolution begin",
    ],
    "when did india become a republic": [
        "when is republic day",
        "india's republic day",
    ],
    "how does a rainbow form": [
        "why do rainbows appear",
        "what makes a rainbow appear",
    ],
}


def openings(q):
    return [
        q,
        "please " + q,
        "can you " + q,
        q + " please",
        "hey citta " + q,
        "could you tell me " + q,
    ]


def build(base, out, steps):
    if digest(base / "model.pt") != PARENT or steps < 1:
        raise ValueError("Expected the expanded Medium checkpoint and positive steps")
    torch.set_num_threads(3)
    torch.manual_seed(31)
    rng = random.Random(31)
    state = torch.load(base / "model.pt", map_location="cpu", weights_only=True)
    if digest(base / "tokenizer.json") != state["tokenizer"]:
        raise ValueError("Tokenizer mismatch")
    model = MindMomentEngine(**state["config"])
    model.load_state_dict(state["weights"])
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    rows = state["router"]["medium"]
    for line in NEW.splitlines():
        domain, qs, a, b = line.split("|")
        rows.append((domain, qs.split(";"), a, b))
    episodes = []
    for domain, qs, a, b in rows:
        qs.extend(MORE.get(qs[0], []))
        if qs[0].startswith("what is the capital of "):
            city = qs[3].removeprefix("where is ")
            qs.extend(
                [
                    f"where is {city} located",
                    f"which country has {city} as its capital city",
                ]
            )
        for q in qs:
            for phrase in openings(q):
                action = 3 if domain == "chat" else 2
                episodes.append(
                    dict(
                        turns=[
                            dict(q=phrase, a=a, label=0, action=action),
                            dict(
                                q=rng.choice(["go on", "tell me more", "more details"]),
                                a=b,
                                label=0,
                                action=action,
                            ),
                        ]
                    )
                )
    batch = tensors(episodes, model, tok, focused=True)
    out.mkdir(parents=True, exist_ok=False)
    copyfile(base / "tokenizer.json", out / "tokenizer.json")
    opt = torch.optim.AdamW(model.parameters(), lr=0.00022)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00003)
    losses = []
    for i in range(steps):
        turns = 2 if i % 4 == 0 else 1
        ids = torch.randint(len(episodes), (10,))
        opt.zero_grad()
        lm, _ = loss(model, [x[ids, :turns] for x in batch])
        lm.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        losses.append(lm.item())
        if (i + 1) % 40 == 0:
            print(i + 1, sum(losses[-40:]) / 40, flush=True)
    state.update(
        parent=PARENT,
        steps=steps,
        cards=len(rows),
        episodes=len(episodes),
        metrics=dict(mean_final_loss=sum(losses[-20:]) / len(losses[-20:])),
        weights=model.state_dict(),
    )
    save(state, out / "model.pt")
    (out / "sha256").write_text(digest(out / "model.pt"))
    (out / "manifest.json").write_text(
        json.dumps(
            {k: v for k, v in state.items() if k not in ("router", "weights")}, indent=2
        )
    )
    print(len(episodes), len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=240)
    build(**vars(p.parse_args()))
