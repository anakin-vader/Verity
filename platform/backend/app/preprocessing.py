"""A single versioned text contract shared by training and inference."""
from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

PREPROCESSING_VERSION = "fakeddit-title-v1"
_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_TAG = re.compile(r"<[^>]{1,200}>")
_TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)?|[!?]", re.UNICODE)


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Text must be a string")
    text = unicodedata.normalize("NFKC", html.unescape(text))
    text = _URL.sub(" url ", text)
    text = _TAG.sub(" ", text)
    return " ".join(text.lower().split())


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(normalize_text(text))


@dataclass
class Vocabulary:
    token_to_id: dict[str, int]
    max_length: int = 64

    @classmethod
    def fit(cls, texts: Iterable[str], max_size: int = 16000, max_length: int = 64) -> "Vocabulary":
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(tokenize(text))
        # Stable tie breaking makes the vocabulary reproducible across processes.
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        mapping = {"<pad>": 0, "<unk>": 1}
        mapping.update({token: i + 2 for i, (token, _) in enumerate(ranked[:max_size - 2])})
        return cls(mapping, max_length)

    def encode(self, text: str) -> tuple[list[int], dict]:
        tokens = tokenize(text)
        if not tokens or not any(any(c.isalnum() for c in token) for token in tokens):
            raise ValueError("Text must contain words or numbers")
        used = tokens[:self.max_length]
        ids = [self.token_to_id.get(token, 1) for token in used]
        unknown = sum(value == 1 for value in ids)
        details = {
            "token_count": len(tokens),
            "unknown_token_ratio": unknown / max(1, len(used)),
            "truncated": len(tokens) > self.max_length,
        }
        return ids + [0] * (self.max_length - len(ids)), details

    def to_dict(self) -> dict:
        return {"token_to_id": self.token_to_id, "max_length": self.max_length,
                "preprocessing_version": PREPROCESSING_VERSION}

    @classmethod
    def from_dict(cls, value: dict) -> "Vocabulary":
        if value.get("preprocessing_version") != PREPROCESSING_VERSION:
            raise ValueError("Unsupported preprocessing version")
        mapping = value["token_to_id"]
        if mapping.get("<pad>") != 0 or mapping.get("<unk>") != 1:
            raise ValueError("Invalid vocabulary special-token contract")
        return cls(mapping, int(value["max_length"]))
