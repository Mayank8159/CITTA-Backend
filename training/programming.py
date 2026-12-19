"""Fit a separate programming question classifier without changing existing weights."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import torch

from backend.app.inference import digest
from training.cli import save
from training.relevance import fit
from training.scale_data import additions

CARDS = {
    "repeat_call": (
        "function",
        "Yes. You can call a function repeatedly. Each call receives its own arguments and local variables. Shared state can still change between calls.",
        "If double(n) returns n * 2, double(3) returns 6 and double(5) returns 10. You only define double once.",
    ),
    "variable_role": (
        "variable",
        "A variable lets you name a value, use it in different parts of your code and update what the name refers to as the program runs.",
        "After points = 4 and points = points + 2, points refers to 6. The second line uses the old value before assigning the new one.",
    ),
    "return_print": (
        "function",
        "In Python, return ends a function and sends a value to its caller. print displays text. A function that only prints and reaches its end returns None.",
        "If show() only prints 7, x = show() displays 7 and leaves x equal to None. If show() returns 7 instead, x gets 7.",
    ),
    "loop_choice": (
        "loop",
        "Use a for loop to visit items in a sequence. Use a while loop to repeat as long as a condition stays true. Make sure the condition can become false.",
        "Use for item in items to process a list. Use while remaining > 0 to repeat until a changing count reaches zero.",
    ),
    "range_stop": (
        "loop",
        "Python range includes its start and excludes its stop. With a step of one, range(n) gives n integers starting at zero for nonnegative n.",
        "range(2, 5) produces 2, 3 and 4. To include 5 with a step of one, use range(2, 6).",
    ),
    "assignment": (
        "variable",
        "In Python, = assigns a value to a target. The double equals operator == tests whether two values are equal.",
        "After score = 5, score == 5 evaluates to True and score == 4 evaluates to False. Neither comparison changes score.",
    ),
}

DATA = """
repeat_call|can i call a function twice|reusing the same function repeatedly|how many times may i invoke a python function|call a function again with different arguments|can a function run more than once|does each function call have separate variables|multiple calls to one function|can i reuse my function with new inputs|can you invoke functions multiple times|what if i call my function again
variable_role|what role does a variable have in code|why name values in a program|why give values names in python|what do i gain by using variables|what is the job of variables in a script|why bother storing values in variables|why is a variable useful when writing programs|what purpose do variables have in code|what is the role of a named value|why should a value have a name
return_print|return versus print|compare printing and returning values|print vs return in python|difference between print and return|how is returning different from printing|why return a value instead of printing|does print return a result|should a function print or return|difference between displaying and returning a value|are print and return the same
loop_choice|for versus while|for loop vs while loop|which loop should i choose for or while|compare while and for in python|when to use while instead of for|when is a for loop better than while|difference between a for loop and a while loop|choosing between while and for loops|should i use for or while|how do while loops differ from for loops
range_stop|does range include the stop value|python range endpoint|why does range exclude the last number|does python range include its end|explain the end of a range|where does range stop in python|is the upper bound of range included|python range missing final value|why is range one short|is range inclusive or exclusive
assignment|assignment versus equality|difference between equals and double equals|single equal sign vs double equal sign|compare assignment and equality operators|how do i test equality instead of assigning|why two equals signs in python|difference between comparison and assignment|assigning values versus comparing them|what is the equality operator in python|how do assignment and comparison differ
variable_role|what job does a variable have in software|what is the purpose of giving a value a name|why use a variable name for a value|how do variables help a programmer|what job do variables do in scripts|why give the value a name|what job does a variable perform|what is a variable for in a computer
unknown|where to print shipping labels|post a return parcel|can you print my return postage label|how to arrange a return to the store|i want to return a damaged printer|print a label to send a box back|how do i return something i bought in a shop|how to print a receipt|how far away is the mountain range|what is the highest peak of the range|can you see mountains from the valley|range of a wireless router|extend the wifi range|compare the price range|what is the range of a car|how do i make a phone call twice|how to call an international number|what is a variable interest rate
unknown|return a package by mail|print an address label|i need to make a phone call|what is the range of a battery|when will the mail arrive|print my boarding pass|can i return a broken phone|book a venue for an event|how do i compare prices|what is an independent variable in biology
""".strip()


def examples():
    for line in DATA.splitlines():
        key, *prompts = line.split("|")
        for prompt in prompts:
            yield prompt, key


def export(base, out, scale=False):
    parent = digest(base / "model.pt")
    if parent != (base / "sha256").read_text().strip():
        raise ValueError("Parent checksum mismatch")
    state = torch.load(base / "model.pt", map_location="cpu", weights_only=True)
    raw = (base / "intents.json").read_bytes()
    if (
        state["tokenizer"] != digest(base / "tokenizer.json")
        or state["relevance"]["dataset_sha256"] != hashlib.sha256(raw).hexdigest()
        or not state["router"].get("lessons")
        or ("questions" in state["router"]) != scale
    ):
        raise ValueError(
            "Expected a matching programming export for --scale, otherwise a breadth export"
        )
    negatives = [(q, "unknown") for q, _ in json.loads(raw)]
    rows = negatives + list(examples())
    if scale:
        data = (base / "questions.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != state["programming"]["dataset_sha256"]:
            raise ValueError("Question dataset mismatch")
        rows = json.loads(data) + list(additions())
        state["router"]["advanced"] = True
    head = fit(rows, balanced=True)
    head["anchors"] = {label: label for label in head["labels"]} | {
        "clarify": "clarify"
    }
    state["router"].update(questions=head, cards=CARDS)
    data = json.dumps(rows).encode()
    state["programming"] = dict(
        parent=parent,
        training_examples=len(rows),
        dataset_sha256=hashlib.sha256(data).hexdigest(),
        classifier_parameters=head["coef"].numel() + head["bias"].numel(),
    )
    manifest = json.loads((base / "manifest.json").read_text())
    manifest["programming"] = state["programming"]
    out.mkdir(parents=True, exist_ok=False)
    for name in ("tokenizer.json", "intents.json"):
        copyfile(base / name, out / name)
    (out / "questions.json").write_bytes(data)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    save(state, out / "model.pt")
    (out / "sha256").write_text(digest(out / "model.pt"))
    print(state["programming"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scale", action="store_true")
    export(**vars(p.parse_args()))
