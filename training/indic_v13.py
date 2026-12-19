"""Train two small supervised heads without changing the v12 reply decoder."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import torch
from torch import nn

from backend.app.indic import tokens
from backend.app.reply_heads import concepts, tone_features
from training.cli import digest, save
from training.indic_daily import course

PARENT = "63cef047599d8520a0726b6db7f90051b4f82787884fa7c16a7a917602ac9f26"
# Synthetic targets in model.keys order. These describe the speaker's wording.
BASE = [0.08, 0.04, 0.02, 0.03, 0.12, 0.64]
TONE = [
    (
        [0.57, 0.01, 0.01, 0.02, 0.30, 0.71],
        "hello|hi|thanks|thank you|नमस्ते|नमस्कार|धन्यवाद|namaste|namaskar|shukriya|dhanyavaad",
    ),
    (
        [0.22, 0.19, 0.01, 0.06, 0.12, 0.87],
        "here to listen|i hear you|sounds difficult|that sounds hard|सुन रहा|सुन सकता|sun sakta|saath hoon",
    ),
    (
        [0.90, 0.01, 0.01, 0.01, 0.22, 0.52],
        "wonderful|great job|well done|congratulations|happy|glad|correct|nice work|delighted|welcome|सही जवाब|बहुत बढ़िया|शाबाश|खुशी|sahi jawab|bahut badhiya|khushi",
    ),
    (
        [0.04, 0.78, 0.04, 0.12, 0.08, 0.35],
        "sad|grieving|heartbroken|upsetting|that hurts|sorry for your loss|दुखी|उदास|अफ़सोस|दुख हुआ|udaas|dukhi|afsos",
    ),
    (
        [0.01, 0.16, 0.87, 0.10, 0.04, 0.12],
        "furious|angry|infuriating|outraged|गुस्सा|नाराज़|क्रोधित|gussa|naraz",
    ),
    (
        [0.02, 0.12, 0.05, 0.85, 0.19, 0.16],
        "afraid|scared|frightened|terrified|worried|डर|डरावना|चिंतित|darr|ghabrahat",
    ),
    (
        [0.16, 0.03, 0.01, 0.04, 0.87, 0.50],
        "?|curious|wondering|let's explore|tell me more|could you clarify|जिज्ञासा|बताइए|जानना|bataiye|jaanna",
    ),
    (
        [0.18, 0.02, 0.01, 0.02, 0.10, 0.91],
        "take your time|one step|slowly|calm|gently|no rush|धीरे|आराम से|शांत|aaram se|dheere|shaant",
    ),
    (
        BASE,
        "not happy|not angry|not afraid|not sad|not correct|incorrect|sahi nahi|सही नहीं|answer|reply|write|calculate|state|history|story",
    ),
]
EXTRA = {
    "plan": [
        "organize schedule day;daily routine planning;organise time tasks",
        "दिनचर्या बनाना;दिन व्यवस्थित करना;दिन योजना बनाना",
        "din schedule banana;daily routine banao;din plan karna",
    ],
    "focus": [
        "concentrate better;stay focused studying;avoid distractions;keep losing focus",
        "बार बार ध्यान भटकता;एकाग्रता बढ़ाना;ध्यान लगाना;पढ़ाई ध्यान केंद्रित",
        "dhyan baar baar bhatakta;focus nahi hota;concentration badhana",
    ],
    "bored": [
        "bored at home;boredom ideas;something fun",
        "बोरियत दूर करना;बोर हो गया;मन नहीं लग रहा",
        "boriyat ho rahi;bore ho gaya;fun ideas do",
    ],
    "apology": [
        "apologize sincerely;apologise friend;say sorry friend;make an apology",
        "दोस्त माफी माँगना;माफ़ी मांगना;सॉरी बोलना",
        "dost sorry bolna;sorry bolu;dost maafi maangu",
    ],
    "shopping": [
        "shopping list groceries;grocery checklist;plan grocery shopping",
        "किराने सामान सूची;राशन खरीदारी लिस्ट;खरीदारी सूची बनाना",
        "rashan list banana;grocery list banao;kirana list",
    ],
    "packing": [
        "packing checklist;travel packing essentials;pack suitcase;trip luggage",
        "यात्रा सामान पैक;सफर सामान;पैकिंग सूची",
        "trip packing list;safar samaan;travel packing karu",
    ],
}


def fit_tone(extra=()):
    examples = [
        (tone_features(text), target)
        for target, phrases in (*TONE, *extra)
        for text in phrases.split("|")
    ]
    # Keep whole cues. A fragment such as "your" in "sorry for your loss"
    # should not cause sadness on unrelated replies.
    vocab = set()
    for features, _ in examples:
        pairs = {w for w in features if " " in w}
        vocab.update(pairs or features)
    index = {word: i for i, word in enumerate(sorted(vocab))}
    x = torch.zeros(len(examples), len(index))
    for i, (features, _) in enumerate(examples):
        for word in features:
            if word in index:
                x[i, index[word]] = 1
    base = torch.tensor(BASE)
    y = torch.tensor([t for _, t in examples]) - base
    weights = x.T @ torch.linalg.solve(x @ x.T + 0.12 * torch.eye(len(x)), y)
    return dict(index=index, weights=weights, base=base, examples=len(examples))


def fit_intent():
    rows = []
    samples = []
    for i, (key, _, _, lang, qs, *_) in enumerate(course(True)):
        if key not in EXTRA:
            continue
        extra = EXTRA[key][["en", "hi", "mix"].index(lang)].split(";")
        for q in [*qs, *extra]:
            samples.append((concepts(tokens(q)), len(rows)))
        rows.append(i)
    index = {
        word: i
        for i, word in enumerate(sorted({t for words, _ in samples for t in words}))
    }
    reject = len(rows)
    for key, _, _, _, qs, *_ in course():
        for q in qs:
            samples.append((concepts(tokens(q)), reject))
    owners = [set() for _ in index]
    x = torch.zeros(len(samples), len(index))
    for i, (words, label) in enumerate(samples):
        for w in words:
            if w in index:
                x[i, index[w]] = 1
                if label != reject:
                    owners[index[w]].add(label)
    y = torch.tensor([label for _, label in samples])
    net = nn.Linear(len(index), reject + 1)
    opt = torch.optim.AdamW(net.parameters(), lr=0.08)
    for _ in range(180):
        loss = nn.functional.cross_entropy(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(
        rows=rows,
        index=index,
        owners=[sorted(v) for v in owners],
        weights=net.weight.detach(),
        bias=net.bias.detach(),
        examples=len(samples),
    )


def train(base, out):
    if digest(base / "model.pt") != PARENT:
        raise ValueError("Expected Medium v12 final")
    torch.manual_seed(13)
    torch.set_num_threads(1)
    state = torch.load(base / "model.pt", weights_only=True, map_location="cpu")
    if digest(base / "tokenizer.json") != state["tokenizer"]:
        raise ValueError("Tokenizer mismatch")
    tone = fit_tone()
    intent = fit_intent()
    state["reply_tone"] = tone
    state["indic"]["intent_head"] = intent
    info = dict(
        reply_examples=tone["examples"], intent_examples=intent["examples"], base=PARENT
    )
    state["reply_heads"] = info
    out.mkdir(parents=True, exist_ok=False)
    copyfile(base / "tokenizer.json", out / "tokenizer.json")
    save(state, out / "model.pt")
    checksum = digest(out / "model.pt")
    (out / "sha256").write_text(checksum)
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf8"))
    (out / "manifest.json").write_text(
        json.dumps(dict(manifest, reply_heads=info), indent=2)
    )
    print(info, checksum[:16])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    train(**vars(p.parse_args()))
