"""Shared V3 chat serialization, tokenizer metrics and checked Colab shard loader."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

TOKENIZER_SHA = "ff68638b8b50e66f14c21bfafdd2a4c07b65fdfc1177934f9fc1cb51b2a4c578"
STAGES = ("pretraining", "instruction", "conversation", "multilingual")
SPLITS = ("train", "validation", "test")
SYSTEM = "You are CITTA. Answer the user clearly and honestly."
ROLES = ("system", "user", "assistant", "context", "tool")


def digest(file):
    with Path(file).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(tok, text):
    safe = re.sub(r"<(?=\||(?:pad|bos|eos|unk)>)", "＜", text.strip())
    return tok.encode(safe, add_special_tokens=False).ids


def prompt_ids(tok, messages, max_tokens=384):
    """Use ordinary byte BPE text for role markers. Previous answers end in EOS."""
    if (
        not messages
        or messages[-1]["role"] != "user"
        or not messages[-1]["content"].strip()
    ):
        raise ValueError("Expected a final user message")

    def block(role, text):
        if role not in ROLES:
            raise ValueError("Unsupported role")
        return (
            tok.encode(f"<|{role}|>\n").ids
            + encode(tok, text)
            + ([2] if role == "assistant" else [])
            + tok.encode("\n").ids
        )

    system = messages[0]["content"] if messages[0]["role"] == "system" else SYSTEM
    head = [1] + block("system", system)
    tail = block("user", messages[-1]["content"]) + tok.encode("<|assistant|>\n").ids
    if len(head) + len(tail) > max_tokens:
        raise ValueError("Current question and system exceed prompt budget")
    history = []
    groups = []
    for m in messages[int(messages[0]["role"] == "system") : -1]:
        if m["role"] == "system":
            raise ValueError("System must be first")
        if not groups or m["role"] != "assistant":
            groups.append([])
        groups[-1].extend(block(m["role"], m["content"]))
    for group in reversed(groups):
        if len(head) + len(history) + len(tail) + len(group) <= max_tokens:
            history = group + history
        else:
            break
    return head + history + tail


def supervised(tok, messages, context=512):
    """Only the final assistant completion and its EOS contribute targets."""
    if messages[-1]["role"] != "assistant" or not messages[-1]["content"].strip():
        raise ValueError("Expected an assistant answer")
    answer = encode(tok, messages[-1]["content"]) + [2]
    question = prompt_ids(tok, messages[:-1], context + 1 - len(answer))
    n = len(question) + len(answer)
    data = np.zeros((context + 1, 3), dtype=np.uint16)
    data[:n, 0] = question + answer
    data[len(question) : n, 1] = 1
    return data


def audit_tokenizer(tok):
    if isinstance(tok, str):
        tok = Tokenizer.from_str(tok)
    samples = {
        "English": "A quiet river flows between two hills.",
        "Hindi": "एक छोटी नदी दो पहाड़ियों के बीच बहती है।",
        "Hinglish": "Kal subah hum dono market jayenge.",
        "programming": "def square(x):\n    return x ** 2",
        "mathematics": "∫ x² dx = x³ / 3 + C",
        "science": "Mitochondria generate adenosine triphosphate.",
        "Indian names": "Srinivasa Ramanujan सावित्रीबाई फुले",
        "informal": "hey, u free tmrw? gonna grab lunch",
        "punctuation": "?! … / — : ; , [ ] { }",
        "numbers": "3.14159 1,024 2026 १२३४",
        "Unicode": "中文 café 🦋 ₹",
    }
    stats = {}
    for group, text in samples.items():
        ids = tok.encode(text).ids
        stats[group] = dict(
            tokens=len(ids),
            tokens_per_word=len(ids) / len(text.split()),
            chars_per_token=len(text) / len(ids),
            unknown_rate=ids.count(3) / len(ids),
            vocabulary_utilization=len(set(ids)) / tok.get_vocab_size(),
            round_trip=tok.decode(ids) == text,
            prompt_tokens=len(prompt_ids(tok, [dict(role="user", content=text)])),
        )
    return stats


def prepare(stage, root, tokenizer):
    """Prefer explicitly supplied stage directory. Never silently skip bad shards."""
    if stage not in STAGES:
        raise ValueError("Unsupported stage")
    path = Path(root) / stage
    if not path.is_dir():
        raise FileNotFoundError(f"Required {stage} shard directory is unavailable")
    meta = json.loads((path / "manifest.json").read_text(encoding="utf8"))
    if (
        meta["stage"] != stage
        or meta["hashes"]["tokenizer.json"] != TOKENIZER_SHA
        or digest(path / "tokenizer.json") != TOKENIZER_SHA
    ):
        raise ValueError("Incompatible stage or tokenizer hash")
    supplied = (
        Tokenizer.from_str(tokenizer) if isinstance(tokenizer, str) else tokenizer
    )
    if Tokenizer.from_file(str(path / "tokenizer.json")).to_str() != supplied.to_str():
        raise ValueError("Tokenizer mismatch")
    for name in SPLITS:
        file = path / f"{name}.npy"
        if digest(file) != meta["hashes"][file.name]:
            raise ValueError(f"Corrupt shard {file.name}")
        data = np.load(file, allow_pickle=False, mmap_mode="r")
        expected = (3,) if stage == "pretraining" else (513, 3)
        if data.shape[1:] != expected or data.dtype != np.uint16 or not len(data):
            raise ValueError("Invalid tensor")
        ids, mask = data[..., 0], data[..., 1]
        if (
            ids.max() >= 16384
            or mask.max() > 1
            or np.any((ids == 0) & (mask != 0))
            or np.any(mask[..., 0])
            or mask.sum() != meta["targets"][name]
            or not mask.sum()
        ):
            raise ValueError("Invalid IDs or targets")
    return path
