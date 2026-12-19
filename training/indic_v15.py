"""Train v15 adaptive alternatives and package the pinned legacy English fallback."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import torch

from training.cli import digest, save
from training.indic_train import train_replies
from training.indic_v14 import examples

BASE = "e6c7adf6075e51f801442d5c619ee65529f518ee87dc381a23fb6337d7c0ca25"
SMALL = "793a39d4685a1a1231bf2e0f3c0f2bdbc39bc92e0a68633dd6f1501fc7418705"
MORE = """
plan|gentle|Take one step. Divide your list into today and later. Move anything that can wait to the second list.|आराम से दो सूचियाँ बनाएँ। एक आज के लिए और दूसरी उन कामों की जो बाद में हो सकते हैं।|Aaram se do lists banao. Ek aaj ke liye aur doosri un kaamon ki jo baad mein ho sakte hain.
plan|upbeat|Wonderful! Make a short playlist for your first task. When it ends, check what you finished and choose your next goal.|बहुत बढ़िया! पहले काम के लिए कुछ गाने चुनें। गाने खत्म होने पर देखें कि कितना हुआ और अगला लक्ष्य तय करें।|Bahut badhiya! Pehle task ke liye kuch gaane chuno. Playlist khatam ho toh progress dekho aur agla goal chuno.
focus|gentle|No rush. Clear a space for just one notebook. Write down the next tiny action and start there.|धीरे शुरू करें। मेज़ पर बस एक कॉपी रखें। उसमें अगला छोटा कदम लिखें और वहीं से शुरू करें।|Dheere shuru karo. Table par ek notebook rakho. Usmein agla chhota step likho aur wahin se shuru karo.
focus|upbeat|Try beating your last score! Count how many practice questions you can finish carefully in five minutes.|पाँच मिनट में कितने सवाल ध्यान से हल कर सकते हैं? अपना पिछला रिकॉर्ड तोड़ने की कोशिश करें।|Paanch minute mein kitne questions dhyan se kar paoge? Apna pichhla record todne ki koshish karo.
bored|gentle|Take your time. Draw the view from a window using just three lines. It doesn't have to look perfect.|आराम से खिड़की के बाहर का दृश्य तीन रेखाओं में बनाएँ। तस्वीर एकदम सही होना ज़रूरी नहीं है।|Aaram se khidki ke bahar ka scene teen lines mein draw karo. Perfect banana zaroori nahi hai.
bored|upbeat|Here's a challenge! Invent a new sport using a paper ball and a cup. What would you call it?|कागज़ की गेंद और एक कप से नया खेल बनाइए। आप उसका क्या नाम रखेंगे?|Paper ball aur cup se naya game banao. Uska kya naam rakhoge?
apology|gentle|Take your time. Read the apology aloud. If you hear yourself making excuses, try starting again with what happened.|आराम से माफ़ी का संदेश पढ़ें। अगर उसमें बहाने लगें तो पहले साफ़ लिखें कि क्या हुआ।|Aaram se sorry ka message padh lo. Agar excuses lagein toh pehle seedha likho ki kya hua.
apology|upbeat|Turn your apology into a concrete offer. If you missed a promise, suggest a time when you can keep it.|माफ़ी के साथ सुधार का प्रस्ताव रखें। वादा पूरा नहीं हुआ तो उसे पूरा करने का समय सुझाएँ।|Sorry ke saath sudhar ka plan do. Agar promise poora nahi hua toh use poora karne ka time batao.
shopping|gentle|One step at a time. Group the list by aisle and tick off each item as it goes into your basket.|धीरे चलें। सामान को दुकान के हिस्सों के हिसाब से लिखें। जो टोकरी में डालें उस पर निशान लगाएँ।|Dheere chalo. Samaan ko store ke sections ke hisaab se likho. Basket mein daalte hi tick karo.
shopping|upbeat|Pick a colorful ingredient you rarely use. What could you cook with it and something already in your kitchen?|एक रंगीन सब्ज़ी चुनें जो कम बनाते हैं। घर की किसी चीज़ के साथ उससे क्या बनाएँगे?|Ek colourful sabzi chuno jo kam banate ho. Ghar ki kisi cheez ke saath usse kya banaoge?
packing|gentle|No rush. Keep a small bag for things you need on the way. Check it once before you leave.|आराम से रास्ते की ज़रूरी चीज़ें छोटे बैग में रखें। निकलने से पहले उसे एक बार जाँच लें।|Aaram se raste ki zaroori cheezein chhote bag mein rakho. Nikalne se pehle ek baar check kar lo.
packing|upbeat|Wonderful! Pack a small travel journal. On the first page, write three things you're hoping to discover.|बहुत बढ़िया! एक छोटी डायरी रखें। पहले पन्ने पर तीन चीज़ें लिखें जो यात्रा में देखना चाहते हैं।|Bahut badhiya! Ek chhoti diary rakho. Pehle page par teen cheezein likho jo trip par dekhna chahte ho.
"""


def more():
    for line in MORE.strip().splitlines():
        key, style, *texts = line.split("|")
        for lang, text in zip(("en", "hi", "mix"), texts, strict=True):
            yield (key, style + "_more", lang), text


def load(path, pin):
    if digest(path / "model.pt") != pin:
        raise ValueError("Unexpected parent")
    state = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    if digest(path / "tokenizer.json") != state["tokenizer"]:
        raise ValueError("Tokenizer mismatch")
    return state


def train(base, small, out):
    state = load(base, BASE)
    legacy = load(small, SMALL)
    plans, replies = zip(*list(examples()) + list(more()))
    data = train_replies(replies)
    data["plans"] = plans
    data["extended"] = True
    state["adaptive"] = data
    state["legacy"] = (legacy, (small / "tokenizer.json").read_text(encoding="utf8"))
    info = dict(
        parent=BASE,
        replies=len(plans),
        epochs=data["epochs"],
        parameters=data["parameters"],
        compatibility=SMALL,
    )
    state["adaptation"] = info
    state["name"] = "citta-medium-v15"
    out.mkdir(parents=True, exist_ok=False)
    copyfile(base / "tokenizer.json", out / "tokenizer.json")
    save(state, out / "model.pt")
    checksum = digest(out / "model.pt")
    (out / "sha256").write_text(checksum)
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf8"))
    (out / "manifest.json").write_text(
        json.dumps(dict(manifest, adaptation=info, name=state["name"]), indent=2)
    )
    print(info, checksum[:16])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["base", "small", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    train(**vars(p.parse_args()))
