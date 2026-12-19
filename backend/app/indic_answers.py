"""Bounded short-answer grading and paraphrases for the v12 course."""

import re
import unicodedata

# Each pair lists accepted answers and unambiguous distractors. Other responses
# can be valid, especially for open questions, so never infer a wrong answer.
ANSWERS = {
    "ashoka": (
        "मौर्य|मौर्य वंश|maurya|mauryan|maurya dynasty|mauryan dynasty|maurya vansh",
        "gupta|गुप्त|mughal|मुगल",
    ),
    "gandhi": (
        "अहिंसा|अहिंसक प्रतिरोध|सत्याग्रह|ahimsa|nonviolence|non violence|nonviolent resistance|satyagraha",
        "violence|हिंसा|hinsa",
    ),
    "nalanda": (
        "बिहार|bihar|बिहार राज्य|bihar state",
        "दिल्ली|delhi|punjab|पंजाब|rajasthan",
    ),
    "qutb": ("दिल्ली|नई दिल्ली|delhi|new delhi|dilli", "mumbai|मुंबई|agra|आगरा|jaipur"),
    "gita": (
        "कृष्ण और अर्जुन|अर्जुन और कृष्ण|श्री कृष्ण और अर्जुन|krishna and arjuna|krishna and arjun|krishna aur arjun|arjun aur krishna|arjuna and krishna",
        "ram and lakshman|राम और लक्ष्मण",
    ),
    "bhakti": ("भजन|भजन गाना|पूजा|bhajan|bhajan gaana|singing bhajans|puja|prayer", ""),
    "buddha": (
        "बोधगया|बोध गया|bodhgaya|bodh gaya",
        "delhi|दिल्ली|sarnath|सारनाथ|lumbini|लुंबिनी",
    ),
    "buddhism": (
        "बुद्ध|गौतम बुद्ध|सिद्धार्थ गौतम|buddha|gautam buddha|gautama buddha|siddhartha gautama",
        "mahavira|महावीर|ashoka|अशोक",
    ),
    "mahavira": (
        "महावीर|भगवान महावीर|वर्धमान महावीर|mahavir|mahavira|mahaveer|vardhamana",
        "buddha|बुद्ध|ashoka|अशोक",
    ),
    "jain": ("अहिंसा|ahimsa|ahinsa|nonviolence|non violence", "violence|हिंसा|hinsa"),
    "diwali": (
        "महावीर|महावीर का निर्वाण|महावीर के निर्वाण|mahavir|mahavira|mahaveer|mahavira ke nirvan|mahavira ka nirvana",
        "buddha|बुद्ध",
    ),
    "study": (
        "अपने शब्दों में समझाना|दोहराना|recall|active recall|explain in my own words|apne shabdon mein samjhana|revise",
        "",
    ),
}


def grade(key, raw):
    text = unicodedata.normalize("NFC", raw.casefold()).strip().strip(".!। ")
    text = re.sub(
        r"^(?:my answer is|the answer is|mera jawab|मेरा जवाब|i think|it is|it's|in) ",
        "",
        text,
    )
    text = re.sub(r" (?:mein|में|hai|है|था|thi|tha)$", "", text)
    text = " ".join(text.replace("-", " ").split())
    good, bad = ANSWERS[key]
    if text and text in good.split("|"):
        return "correct"
    if text and text in bad.split("|"):
        return "retry"
    return None


def paraphrase(words):
    text = " " + " ".join(words) + " "
    for phrase, concept in (
        ("भगवान महावीर", "महावीर"),
        ("आज का प्लान बताओ", "आज का प्लान बनाओ"),
        ("पढ़ाई में ध्यान", "ध्यान"),
        ("trip ki packing", "packing"),
        ("का परिचय दीजिए", "के बारे में बताओ"),
        ("का परिचय दें", "के बारे में बताओ"),
        ("किस जगह", "कहाँ"),
        ("kis jagah", "kahan"),
        ("exam preparation tips", "padhai ke tips"),
        ("exam tips", "padhai ke tips"),
        ("how do i concentrate", "how can i focus"),
        ("stay focused", "focus"),
        ("organize my day", "plan my day"),
        ("organise my day", "plan my day"),
        ("i m bored", "i am bored"),
        ("i am bored what now", "i am bored"),
        ("i feel bored", "i am bored"),
        ("i need to say sorry", "help me say sorry"),
        ("grocery shopping list", "grocery list"),
        ("travel checklist", "packing list"),
        ("dhyaan", "dhyan"),
        ("kaise karoon", "kaise karu"),
        ("ध्यान कैसे लगाऊं", "ध्यान कैसे लगाऊँ"),
        ("प्लानिंग", "योजना"),
        ("सफ़र", "सफर"),
        ("मज़ेदार", "मजेदार"),
        ("बोरियत हो रही है", "कुछ मजेदार बताओ"),
    ):
        text = text.replace(" " + phrase + " ", " " + concept + " ")
    return text.split()
