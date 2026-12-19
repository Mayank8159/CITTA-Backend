"""Refit only the conversational head of a verified scaling checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import torch

from backend.app.inference import digest
from backend.app.relevance import words
from training.cli import save
from training.relevance import fit

EXTRA = """
memory|how is a conversation remembered from one message to the next|how does an ai follow earlier turns in a dialogue|what keeps track of things a person told the bot before|how do chatbots keep details from several questions ago|why remember the beginning of an exchange|how does past conversation guide the next answer
attention|how does a transformer give different weights to tokens|how does the model weigh nearby words|what makes a particular token important in context|how can words in a sentence refer to other words|how do transformers connect related words|why are some words more relevant to a language model
learning|how do models improve by making errors|can an ai get better from incorrect predictions|how are training errors used for learning|what do mistakes teach a network|how does a model improve its guesses|how do neural networks benefit from examples of mistakes
privacy|how long do you hold onto messages|will chat logs remain on file|do you retain messages when we stop talking|are my conversations on file after i leave|can someone retrieve my messages later|what happens to the chat once i sign off|are the messages stored after we disconnect|will you keep a copy of this discussion|do chats stay available after a session ends|what do you save about conversations|can outsiders see my chat history|are older messages kept on record|what data is kept when we finish chatting|can anybody else look at these exchanges
feedback|how are my votes on assistant messages handled|does a low rating on this chat help|when i vote on your reply what happens next|what happens to user reactions in the chat|how are chat response scores used|why rate an ai response at all
focus|texts keep pulling me away from work|i get sidetracked whenever i study|every time i sit down my phone interrupts me|how to avoid distractions from messages|i get sidetracked at work any tips|messages break my concentration while working|when i sit down to work i lose focus|how can i ignore texts and get back to work|how to stop my mind drifting as i read|i keep getting distracted by notifications at work|how can i shut out interruptions during my assignment|tips for better concentration on one task|i open my book and immediately get distracted|how do i keep my attention on work with constant messages
planning|how can i manage a long list of priorities|a project feels too big to take on where should i start|how do i get an action list from a goal|what to tackle first in a complicated task|how do i approach a big piece of work|getting organized before starting an assignment
study|how to retain information when studying for school|a quiz is coming up how do i prepare|what helps when revising class notes|how to get the most out of a study session|can you recommend a way to review a lesson|how to study a subject so it sticks
code|what is a good approach to investigating a bug|where do i look when a program gives the wrong result|how to figure out why my script failed|help me diagnose an error in my software|i need a way to reproduce a coding problem|how does one debug a failing application
token|how is a passage divided into tokens|how are words represented as subword units|can a long word be several input tokens|how a paragraph becomes language model input|how is text broken up before the model reads it|what is the smallest chunk of text an llm can read
affect|why would a model keep emotional scores|what does your internal mood indicate|how does a chatbot simulate changes in emotion|explain emotional signals in citta|what is the affect state used for in a conversation|what do these simulated moods mean
impermanence|what does impermanence mean in day to day life|what is the idea that everything changes over time|explain the temporary nature of things|why are experiences always changing|what is meant by saying everything passes|what is the meaning of impermanence in simple terms
unknown|how to send feedback about a bus service|can i complain about my train being late|i have feedback on a restaurant order|where can i leave feedback about an airline|how do i contact railway customer service|who handles complaints about public transport|what is the customer feedback number|submit feedback on a shopping experience|how do i rate a delivery driver|leave a review of my hotel|give feedback to the customer support team|how to file a complaint about a flight cancellation|feedback survey on a purchase|where is the customer complaints desk|does this ticket cover the journey|which trains are running late|how much does a taxi cost|when is the bus due to arrive|can i reschedule a reservation|how do i find the bus route|can you book an appointment for me|how much does a gym membership cost|how can i cancel a monthly subscription|how do i order another item
feedback|how do you handle my feedback|feedback explained simply|describe feedback for me|can you explain your feedback feature|what exactly is assistant feedback|give me an overview of feedback
planning|my workload keeps piling up where do i begin|how to order a list of tasks by priority|what order should i do my tasks in|i have too many tasks to handle at once|how do i set priorities for tasks|what to do when assignments pile up
loop|how to run a chunk of code repeatedly|doing the same thing over and over in python|how to keep running a piece of code|how do i run code many times in a row|how can a script repeat one section|repeat one part of my program multiple times
memory|how can you keep track of what was discussed|how do you recall what i already said|how can a bot remember messages from a while ago|how do you track the context of our conversation|what lets you recall things i told you|what makes it possible to remember prior turns
elaboration|what does this look like in real life|how would that play out|show me how this looks|give me a case where that happens|what is one actual case|give me an example from everyday life|illustrate your point with a concrete case|could you make it easier to understand|can i see how this works in practice|what does that mean in everyday terms|how about an example|one real life example please|show a typical situation|can you relate that to everyday life|could you give me an example of what you mean|can you simplify your last point|put that into simpler words|show me a practical use for that|can you make the idea clear with an example|help me imagine how it works|how would it work in a real situation|give me another concrete case|what is a typical instance of this|can you take me through an example|illustrate this with a situation from daily life|please explain it a bit further|do you have a more specific illustration|could you show an actual example of your point|can you say it in a way i can picture|please give a straightforward demonstration|explain that with a real world case|show me how it would happen
""".strip()


def additions():
    for line in EXTRA.splitlines():
        label, *prompts = line.split("|")
        for prompt in prompts:
            yield prompt, label


def export(base, out):
    parent = digest(base / "model.pt")
    if parent != (base / "sha256").read_text().strip():
        raise ValueError("Parent checksum mismatch")
    state = torch.load(base / "model.pt", map_location="cpu", weights_only=True)
    router = state["router"]
    if not router.get("advanced") or "detail_vocab" in router:
        raise ValueError("Expected scaling candidate")
    for file, expected in [
        ("intents.json", state["relevance"]["dataset_sha256"]),
        ("questions.json", state["programming"]["dataset_sha256"]),
        ("tokenizer.json", state["tokenizer"]),
    ]:
        if digest(base / file) != expected:
            raise ValueError(f"Parent {file} mismatch")
    rows = json.loads((base / "intents.json").read_bytes()) + list(additions())
    trained = fit(rows)
    trained.pop("anchors")
    router.update(trained)
    router["detail_vocab"] = sorted(
        {w for q, label in additions() if label == "elaboration" for w in words(q)}
    )
    router["anchors"]["elaboration"] = router["anchors"]["clarify"]
    data = json.dumps(rows, ensure_ascii=False).encode()
    state["relevance"] = dict(
        parent=parent,
        training_examples=len(rows),
        topics=len(router["labels"]),
        classifier_parameters=router["coef"].numel() + router["bias"].numel(),
        dataset_sha256=hashlib.sha256(data).hexdigest(),
    )
    manifest = json.loads((base / "manifest.json").read_text())
    manifest["relevance"] = dict(
        name="citta-intents-v8",
        source="training/maturity.py",
        synthetic=True,
        **state["relevance"],
    )
    out.mkdir(parents=True, exist_ok=False)
    for file in ("questions.json", "tokenizer.json"):
        copyfile(base / file, out / file)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "intents.json").write_bytes(data)
    save(state, out / "model.pt")
    (out / "sha256").write_text(digest(out / "model.pt"))
    print(state["relevance"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    export(**vars(p.parse_args()))
