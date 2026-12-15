"""Text cleaning, tokenisation and vocabulary.

Design decisions (see report Section 2.5):
* HTML entities are unescaped (the raw file stores ``<`` as ``&lt;``).
* Anonymisation placeholders such as ``<#>``, ``<DECIMAL>`` and ``<TIME>`` only
  occur in ham messages (an artefact of how the corpus was built). They are mapped
  to the same ``xxnum`` token used for real numbers so the model cannot use the
  placeholder itself as a shortcut for "ham".
* URLs, e-mail addresses, long digit strings (phone numbers / short codes) and
  multi-digit numbers are replaced with type tokens. The *presence* of a phone
  number is a useful signal; the exact number is not and would not generalise.
* Text is lower-cased and split into word tokens; ``£ $ € ! ?`` are kept as tokens.
"""
from __future__ import annotations

import html
import re
from collections import Counter
from typing import Iterable

PAD, UNK = "<pad>", "<unk>"

_PLACEHOLDERS = {
    "<#>": " xxnum ",
    "<DECIMAL>": " xxnum ",
    "<TIME>": " xxnum ",
    "<URL>": " xxurl ",
    "<EMAIL>": " xxemail ",
    "<UKP>": " £ ",
}
_URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|\b[\w-]+\.(?:com|net|org|co\.uk|biz|info|ly|me)\b\S*)", re.I
)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
_PHONE_RE = re.compile(r"(?<!\d)\d{5,}(?!\d)")          # phone numbers, short codes
# stand-alone multi-digit numbers (prices, times, years); digits glued to letters
# ("2nite", "fr33") are left alone so SMS slang and obfuscated words stay intact
_NUM_RE = re.compile(r"(?<![a-z0-9])\d{2,4}(?:[.,:]\d+)*(?![a-z0-9])", re.I)
_TOKEN_RE = re.compile(r"xx[a-z]+|[a-z0-9]+(?:'[a-z]+)?|[£$€!?]")


def clean_text(text: str) -> str:
    text = html.unescape(str(text))
    for placeholder, repl in _PLACEHOLDERS.items():
        text = text.replace(placeholder, repl)
    text = _URL_RE.sub(" xxurl ", text)
    text = _EMAIL_RE.sub(" xxemail ", text)
    text = _PHONE_RE.sub(" xxphone ", text)
    text = _NUM_RE.sub(" xxnum ", text)
    text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Clean + split a raw message into word tokens."""
    return _TOKEN_RE.findall(clean_text(text))


class Vocab:
    """Word-level vocabulary built on the training split only (no test leakage)."""

    def __init__(self, itos: list[str]):
        self.itos = list(itos)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.pad_idx = self.stoi[PAD]
        self.unk_idx = self.stoi[UNK]

    @classmethod
    def build(cls, token_lists: Iterable[list[str]], min_freq: int = 2) -> "Vocab":
        counter = Counter(tok for toks in token_lists for tok in toks)
        words = sorted([w for w, c in counter.items() if c >= min_freq],
                       key=lambda w: (-counter[w], w))
        return cls([PAD, UNK] + words)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str], max_len: int) -> list[int]:
        ids = [self.stoi.get(t, self.unk_idx) for t in tokens[:max_len]]
        return ids if ids else [self.unk_idx]

    def to_dict(self) -> dict:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, d: dict) -> "Vocab":
        return cls(d["itos"])
