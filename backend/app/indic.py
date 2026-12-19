"""Small auxiliary decoder for Hindi, Hinglish and additional English lessons."""

import re

import torch
from torch import nn

from .indic_answers import grade, paraphrase
from .medium_generation import select_turn
from .reply_heads import predict_intent, tokens


class IndicDecoder(nn.Module):
    def __init__(self, topics, vocab):
        super().__init__()
        self.plan = nn.Embedding(topics, 128)
        self.embed = nn.Embedding(vocab, 64, padding_idx=0)
        self.gru = nn.GRU(192, 128, batch_first=True)
        self.head = nn.Linear(128, vocab)

    def forward(self, ids, x):
        z = self.plan(ids)
        h, _ = self.gru(
            torch.cat([self.embed(x), z[:, None, :].expand(-1, x.size(1), -1)], dim=2),
            z.unsqueeze(0),
        )
        return self.head(h)

    @torch.inference_mode()
    def generate(self, ids, limit=48):
        z = self.plan(ids)
        h = z.unsqueeze(0)
        token = torch.ones_like(ids)
        done = torch.zeros_like(ids, dtype=torch.bool)
        outputs = []
        for _ in range(limit):
            x = torch.cat([self.embed(token), z], dim=1)
            y, h = self.gru(x[:, None], h)
            token = self.head(y[:, 0]).argmax(-1)
            outputs.append(token)
            done |= token.eq(2)
            if done.all():
                break
        return torch.stack(outputs, dim=1)


# Only wrappers and question particles are optional. Keep entities and
# qualifiers such as "when" in the signature so a different fact is not implied.
SKIP = set(
    """please explain describe tell me about what is the a an of can could you
kya hai hain h tha thi the ka ke ki me mein bare baare batao bataye bataiye mujhe samjhao zara ji par do samjhaao
क्या है हैं था थी थे का के की में बारे बताओ बताइए बताएं मुझे समझाओ समझाइए कृपया जी पर और""".split()
) - {"और"}
MIX = set(
    "kya hai hain h tha thi ka ke ki mein bare baare batao bataye bataiye mujhe samjhao zara ji namaste namaskar dhanyavaad dhanyawad shukriya kaise kitni kaun kon kab kahan kaha kyun kyu kisne kiski matlab aur samjhaao".split()
)
SPELLING = dict(
    meaning="matlab",
    kon="kaun",
    kaha="kahan",
    kyu="kyun",
    azad="azaad",
    azadi="azaadi",
    dharm="dharma",
    geeta="gita",
    qutb="qutub",
    ramayana="ramayan",
    ashoka="ashok",
    mahaveer="mahavir",
    mahavira="mahavir",
    buddh="buddha",
    baudh="bauddh",
    deepavali="diwali",
    deepawali="diwali",
    paryushana="paryushan",
)
SPELLING.update(
    {
        "करूँ": "करूं",
        "गाँधी": "गांधी",
        "साँची": "सांची",
        "कहाँ": "कहां",
        "हिन्दू": "हिंदू",
        "नालन्दा": "नालंदा",
        "आज़ादी": "आजादी",
        "आज़ाद": "आजाद",
        "कौनसे": "कौन",
    }
)


def language(ws):
    if any(re.search(r"[\u0900-\u097f]", w) for w in ws):
        return "hi"
    return "mix" if set(ws) & MIX or ws == ["char", "arya", "satya"] else "en"


def signature(ws):
    return " ".join(SPELLING.get(w, w) for w in ws if w not in SKIP)


FOLLOWUPS = {
    "en": {
        "go on",
        "tell me more",
        "more",
        "what else",
        "continue",
        "explain further",
        "more details",
    },
    "hi": {
        "और बताओ",
        "थोड़ा और बताओ",
        "और बताइए",
        "आगे बताओ",
        "फिर क्या हुआ",
        "और",
        "विस्तार से बताओ",
    },
    "mix": {
        "aur batao",
        "aur bataiye",
        "thoda aur batao",
        "aage batao",
        "aur",
        "aur btao",
        "phir kya hua",
    },
}
SWITCH = {
    "हिंदी में": "hi",
    "हिन्दी में": "hi",
    "हिंदी में बताओ": "hi",
    "hindi mein": "hi",
    "hindi me batao": "hi",
    "in hindi": "hi",
    "in english": "en",
    "english mein": "en",
    "in hinglish": "mix",
    "hinglish mein": "mix",
}


VARIANTS = {
    "दीपावली": "दिवाली",
    "दीवाली": "दिवाली",
    "क़ुतुब": "कुतुब",
    "मतलब": "अर्थ",
    "arth": "matlab",
    "बताइये": "बताइए",
    "btao": "batao",
    "samjhaiye": "samjhao",
    "बताइएगा": "बताइए",
    "hoti": "hai",
    "hota": "hai",
    "hote": "hain",
}


def flexible_signature(words):
    # Preserve every content word and its multiplicity. Never match a subset.
    normalized = [VARIANTS.get(w, w) for w in words]
    if set(normalized) & {
        "buddha",
        "buddh",
        "mahavir",
        "mahavira",
        "mahaveer",
        "ashok",
        "ashoka",
        "gandhi",
    }:
        normalized = [w for w in normalized if w not in {"kaun", "kon"}]
    text = " ".join(normalized).replace("मनाई जाती", "मनाते")
    return " ".join(sorted(signature(text.split()).split()))


def flexible_routes(routes):
    index = {}
    for lang in ("hi", "mix"):
        for phrase, row in routes.get(lang, {}).items():
            key = (lang, flexible_signature(phrase.split()))
            if key[1] and index.setdefault(key, row) != row:
                raise ValueError("Ambiguous multilingual wording")
    return index


# Only allow a specific question when the detail actually addresses it.
DETAILS = {
    "buddha": (
        "उन्हें ज्ञान कहाँ मिला",
        "ज्ञान कहाँ प्राप्त हुआ",
        "unhe gyaan kahan mila",
        "gyan kahan mila",
    ),
    "mahavira": (
        "उन्होंने क्या सिखाया",
        "उनकी शिक्षाएँ",
        "unhone kya sikhaya",
        "unki shiksha",
    ),
    "bhakti": ("उदाहरण दो", "एक उदाहरण दो", "example do", "ek example do"),
    "gita": ("इसमें क्या बताया गया है", "इसके विषय क्या हैं", "isme kya bataya gaya hai"),
    "ashoka": ("कलिंग युद्ध के बाद क्या हुआ", "कलिंग युद्ध", "kalinga war ke baad kya hua"),
    "nalanda": ("विद्यार्थी कहाँ से आते थे", "students kahan se aate the"),
    "diwali": ("जैन इसे क्यों मनाते हैं", "jain ise kyun manate hain"),
}


QUIZ = {
    "quiz me",
    "practice",
    "सवाल पूछो",
    "मुझसे सवाल पूछो",
    "प्रश्न पूछिए",
    "sawal pucho",
    "sawaal poochho",
}
REVEAL = {
    "answer",
    "show answer",
    "answer batao",
    "jawab batao",
    "जवाब बताओ",
    "उत्तर बताइए",
    "पता नहीं",
}


def practice_words(ws):
    text = " ".join(ws)
    for phrase, replacement in (
        ("के विषय में", "के बारे में"),
        ("के संबंध में", "के बारे में"),
        ("कितनी ऊँची", "ऊंचाई"),
        ("कितनी ऊंची", "ऊंचाई"),
        ("किसे कहते हैं", "क्या है"),
        ("kise kehte hain", "kya hai"),
        ("kise kahte hain", "kya hai"),
        ("ke vishay mein", "ke baare mein"),
        ("kitni oonchi", "kitni unchi"),
        ("ka kya matlab hai", "ka matlab"),
    ):
        text = (
            (" " + text + " ")
            .replace(" " + phrase + " ", " " + replacement + " ")
            .strip()
        )
    return text.split()


class Indic:
    def __init__(self, bundle):
        self.vocab = bundle["vocabulary"]
        self.topics = bundle["topics"]
        self.routes = bundle["routes"]
        self.flexible = flexible_routes(self.routes) if bundle.get("flexible") else {}
        self.practice = bundle.get("practice", [])
        self.everyday = bundle.get("everyday", False)
        self.intent_head = bundle.get("intent_head")
        self.decoder = IndicDecoder(
            (len(self.topics) + len(self.practice)) * 2, len(self.vocab)
        )
        self.decoder.load_state_dict(bundle["weights"])
        self.decoder.eval()

    def position(self, index):
        row, depth = divmod(index, 2)
        if row >= len(self.topics):
            return self.practice[row - len(self.topics)], depth + 2
        return row, depth

    def reply(self, index):
        output = self.decoder.generate(torch.tensor([index]))[0].tolist()
        if 2 not in output:
            raise RuntimeError("Incomplete Indic generation")
        return " ".join(self.vocab[t] for t in output[: output.index(2)])

    def route(self, message, records, step, version, english_router=None):
        ws = tokens(message)
        text = " ".join(ws)
        if self.everyday:
            ws = paraphrase(ws)
        if self.practice:
            ws = practice_words(ws)
        lang = language(ws)
        if (
            self.everyday
            and lang == "en"
            and set(ws) & {"mera", "aaj", "main", "kuch", "karo", "banao", "hu"}
            and signature(ws) in self.routes["mix"]
        ):
            lang = "mix"
        row = self.routes.get(lang, {}).get(signature(ws))
        if self.flexible and row is None and lang != "en" and text not in SWITCH:
            row = self.flexible.get((lang, flexible_signature(ws)))
        detail = False
        recent = next((r for r in records if r.get("kind") == "episodic"), {})
        prev = re.fullmatch(
            r"indic/" + re.escape(version) + r"/(\d{1,4})/([0-3])",
            recent.get("subject") or "",
        )
        if prev and recent.get("step") == step and int(prev[1]) < len(self.topics):
            last = int(prev[1])
            key, _, _, prior_lang = self.topics[last]
            depth = int(prev[2])
            if depth >= 2 and last not in self.practice:
                return None, "unknown", None, prior_lang
            if (
                self.everyday
                and depth == 2
                and text not in SWITCH
                and text not in QUIZ
                and text not in REVEAL
                and text not in FOLLOWUPS[prior_lang]
                and text not in FOLLOWUPS["en"]
                and not (ws and ws[0] in {"और", "aur"})
                and text
                not in {
                    "stop",
                    "cancel",
                    "quit",
                    "bye",
                    "exit",
                    "stop quiz",
                    "बस",
                    "रुको",
                    "bas",
                }
            ):
                verdict = grade(key, message)
                if verdict or (
                    row is None and len(ws) <= 6 and not message.strip().endswith("?")
                ):
                    code = 2 * (len(self.topics) + self.practice.index(last)) + int(
                        verdict == "correct"
                    )
                    return code, verdict or "ungraded", self.topics[last][2], prior_lang
            if last in self.practice and text in QUIZ:
                row, detail = last, 2
            elif last in self.practice and depth == 2 and text in REVEAL:
                row, detail = last, 3
            elif (
                self.flexible
                and prior_lang in ("hi", "mix")
                and prev[2] == "0"
                and any(
                    signature(ws) == signature(tokens(q)) for q in DETAILS.get(key, ())
                )
            ):
                row = last
                detail = True
            elif (
                self.flexible
                and len(ws) > 1
                and ws[0] in ("और", "aur")
                and text not in FOLLOWUPS[lang]
            ):
                row = self.flexible.get((lang, flexible_signature(ws[1:])))
            elif text in SWITCH:
                lang = SWITCH[text]
                row = next(
                    (
                        i
                        for i, t in enumerate(self.topics)
                        if t[0] == key and t[3] == lang
                    ),
                    None,
                )
                detail = depth
                if depth >= 2 and row not in self.practice:
                    return None, "unknown", None, lang
                if row is None and lang == "en" and key in ENGLISH_KEYS.values():
                    topic = next(t for t, k in ENGLISH_KEYS.items() if k == key)
                    return 2 * topic + int(detail), "english_base", None, "en"
            elif text in FOLLOWUPS[prior_lang] or text in FOLLOWUPS["en"]:
                lang = prior_lang
                if prev[2] == "0":
                    row = last
                    detail = True
                elif last in self.practice and depth < 3:
                    row, detail = last, depth + 1
        if text in SWITCH and recent.get("step") == step:
            english = re.fullmatch(
                r"gen/" + re.escape(version) + r"/([0-9]{1,4})(?:/1)?",
                recent.get("subject") or "",
            )
            if english:
                key = ENGLISH_KEYS.get(int(english[1]))
                lang = SWITCH[text]
                row = next(
                    (
                        i
                        for i, t in enumerate(self.topics)
                        if t[0] == key and t[3] == lang
                    ),
                    None,
                )
                detail = recent["subject"].count("/") == 3
        if (
            row is None
            and self.intent_head
            and text not in SWITCH
            and not any(text in phrases for phrases in FOLLOWUPS.values())
        ):
            row = predict_intent(self.intent_head, tokens(message))
            # The learned fallback must not displace an existing English lesson.
            if row is not None and self.topics[row][3] == "en" and english_router:
                if (
                    select_turn(english_router, message, records, step, version)
                    is not None
                ):
                    return None
        if row is not None:
            _, domain, reference, lang = self.topics[row]
            if detail >= 2:
                return (
                    2 * (len(self.topics) + self.practice.index(row)) + detail - 2,
                    domain,
                    reference,
                    lang,
                )
            return row * 2 + int(detail), domain, reference, lang
        if lang != "en":
            return None, "unknown", None, lang
        return None


# English openings in the pinned Medium v8 checkpoint.
ENGLISH_KEYS = {
    25: "hello",
    26: "well",
    31: "thanks",
    66: "study",
    58: "independence",
    140: "ashoka",
    148: "gandhi",
    149: "salt",
    152: "hindu",
    154: "gita",
    155: "bhakti",
    160: "buddhism",
    161: "buddha",
    162: "truths",
    168: "jain",
    169: "mahavira",
}
