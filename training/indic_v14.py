"""Add an independent decoder for responses to explicit emotional cues."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import torch

from training.cli import digest, save
from training.indic_train import train_replies

PARENT = "da39f57fcff0ab1ac66b8f1324b47879497be306d1097641aa2d24e31dad3232"

DATA = """
listen|sad|That sounds hard. I'm here to listen. What part of today has been hardest for you?|मैं आपकी बात सुन सकता हूँ। आज सबसे मुश्किल क्या लगा?|Main tumhari baat sun sakta hoon. Aaj sabse mushkil kya laga?
listen|worried|Take your time. What's the one thing that's weighing on you most right now?|आराम से बताइए। अभी किस बात की सबसे ज़्यादा चिंता है?|Aaram se batao. Abhi kis baat ki sabse zyada chinta hai?
listen|angry|That sounds frustrating. Do you want to talk through what happened or think about what to do next?|पहले थोड़ा रुक सकते हैं। आप बताना चाहेंगे कि क्या हुआ या आगे क्या करना है उस पर बात करें?|Thoda ruk sakte hain. Kya hua woh batana chahoge ya agla kadam sochen?
listen|happy|That's wonderful! What made you smile today?|बहुत बढ़िया! आज किस बात से आपको खुशी मिली?|Bahut badhiya! Aaj kis baat se khushi mili?
plan|gentle|Take your time. Pick just one thing that needs doing today. Give it a short time slot and leave some room to rest.|आराम से शुरू करें। आज का बस एक ज़रूरी काम चुनें। उसके लिए थोड़ा समय और उसके बाद एक विराम रखें।|Aaram se shuru karo. Aaj ka ek zaroori kaam chuno. Uske liye thoda time aur uske baad ek break rakho.
plan|upbeat|Great! Give your favorite project a spot on today's calendar. Choose one small milestone and a way to celebrate it.|बहुत बढ़िया! आज अपने पसंदीदा काम के लिए समय रखें। एक छोटा लक्ष्य और उसे पूरा करने पर एक इनाम चुनें।|Bahut badhiya! Aaj apne favourite project ka time fix karo. Ek chhota goal aur use poora karne par ek reward chuno.
focus|gentle|Let's take one step. Put the phone aside and spend just two minutes on the first line. Then decide whether to keep going.|धीरे शुरू करें। फोन अलग रखें और दो मिनट सिर्फ़ पहली पंक्ति पर ध्यान दें। फिर तय करें कि आगे बढ़ना है या थोड़ा रुकना है।|Dheere shuru karo. Phone side mein rakho aur do minute bas pehli line par dhyan do. Phir decide karo ki aage badhna hai ya break lena hai.
focus|upbeat|Great! Try a ten-minute sprint. Pick a small finish line, silence notifications and see how far you get.|बहुत बढ़िया! दस मिनट की चुनौती लें। एक छोटा लक्ष्य चुनें और नोटिफिकेशन बंद करके देखें कि कितना कर पाते हैं।|Bahut badhiya! Das minute ka challenge lo. Ek chhota target chuno aur notifications band karke dekho kitna kar paate ho.
bored|gentle|No rush. Pick a song you like and listen for one sound you hadn't noticed before.|आराम से अपना पसंदीदा गाना सुनें। क्या कोई ऐसी धुन सुनाई देती है जिस पर पहले ध्यान नहीं गया?|Aaram se apna favourite gaana suno. Kya koi aisi dhun sunai di jo pehle notice nahi ki thi?
bored|upbeat|Wonderful! Try a photo challenge. Find three ordinary things that look like faces and give each a funny name.|बहुत बढ़िया! ऐसी तीन चीज़ें ढूँढ़ें जो चेहरे जैसी दिखती हों। हर एक को मज़ेदार नाम दें।|Bahut badhiya! Teen aisi cheezein dhoondo jo chehre jaisi dikhti hain. Har ek ko funny naam do.
apology|gentle|Take your time before sending anything. Write one sentence naming what you did, then one saying how you'll make it right.|आराम से पहले एक मसौदा लिखें। एक वाक्य में अपनी गलती मानें और दूसरे में बताएँ कि उसे कैसे सुधारेंगे।|Aaram se pehle ek draft likho. Ek line mein apni galti maano aur doosri mein batao ki use kaise sudharoge.
apology|upbeat|Use that energy to make a sincere repair. Say what you're sorry for, offer a specific change and give your friend time to respond.|अपनी गलती साफ़ शब्दों में स्वीकार करें। बताएँ कि क्या बदलेंगे और दोस्त को अपनी बात कहने का समय दें।|Apni galti saaf shabdon mein maano. Batao ki kya badloge aur dost ko apni baat kehne ka time do.
shopping|gentle|One step is enough to start. Choose tonight's meal, look in the kitchen and write down only what's missing.|धीरे शुरू करें। आज रात का खाना चुनें। रसोई में देखकर सिर्फ़ वही सामान लिखें जो नहीं है।|Dheere shuru karo. Aaj dinner mein kya banana hai chuno. Kitchen check karke bas missing cheezein likho.
shopping|upbeat|Wonderful! Pick a meal you're excited to cook. List its ingredients, check your shelves and add one favorite snack.|बहुत बढ़िया! अपनी पसंद का खाना चुनें। सामग्री लिखें, रसोई में जाँचें और एक पसंदीदा नाश्ता भी जोड़ें।|Bahut badhiya! Apna favourite meal chuno. Ingredients likho, kitchen check karo aur ek pasand ka snack bhi jodo.
packing|gentle|Take it one step at a time. Put your ID, tickets and charger together first. Then check clothes and toiletries against your list.|आराम से पहले पहचान पत्र, टिकट और चार्जर एक जगह रखें। फिर सूची देखकर कपड़े और रोज़मर्रा का सामान रखें।|Aaram se pehle ID, tickets aur charger ek jagah rakho. Phir list dekhkar kapde aur roz ka samaan pack karo.
packing|upbeat|Wonderful! Picture your first day away and pack for it. Check your ID, tickets and charger, then add something fun for the journey.|बहुत बढ़िया! यात्रा के पहले दिन की कल्पना करके सामान रखें। पहचान पत्र, टिकट और चार्जर के साथ रास्ते के लिए कोई खेल भी रखें।|Bahut badhiya! Trip ka pehla din sochkar packing karo. ID, ticket aur charger ke saath safar ke liye koi game bhi rakho.
"""


def examples():
    for line in DATA.strip().splitlines():
        topic, style, *replies = line.split("|")
        for lang, reply in zip(("en", "hi", "mix"), replies, strict=True):
            yield (topic, style, lang), reply


def train(base, out):
    if digest(base / "model.pt") != PARENT:
        raise ValueError("Expected v13 final")
    state = torch.load(base / "model.pt", map_location="cpu", weights_only=True)
    if digest(base / "tokenizer.json") != state["tokenizer"]:
        raise ValueError("Wrong tokenizer")
    plans, replies = zip(*examples())
    if len(set(plans)) != len(plans):
        raise ValueError("Duplicate style")
    data = train_replies(replies)
    data["plans"] = plans
    state["adaptive"] = data
    info = dict(
        parent=PARENT,
        replies=len(plans),
        epochs=data["epochs"],
        parameters=data["parameters"],
    )
    state["adaptation"] = info
    out.mkdir(parents=True, exist_ok=False)
    copyfile(base / "tokenizer.json", out / "tokenizer.json")
    save(state, out / "model.pt")
    checksum = digest(out / "model.pt")
    (out / "sha256").write_text(checksum)
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf8"))
    (out / "manifest.json").write_text(
        json.dumps(dict(manifest, adaptation=info), indent=2)
    )
    print(info, checksum[:16])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    train(**vars(p.parse_args()))
