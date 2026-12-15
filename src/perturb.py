"""Character-level text perturbations.

Used for two things:
1. Robustness evaluation: simulate obfuscation tricks that spammers use
   ("FR33 pr1ze", deliberate typos) on the held-out test messages.
2. Data augmentation (experiment E8): random noise applied to training messages.
"""
from __future__ import annotations

import random

LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}
KEYBOARD_NEIGHBOURS = {
    "a": "qs", "b": "vn", "c": "xv", "d": "sf", "e": "wr", "f": "dg", "g": "fh",
    "h": "gj", "i": "uo", "j": "hk", "k": "jl", "l": "k", "m": "n", "n": "bm",
    "o": "ip", "p": "o", "q": "w", "r": "et", "s": "ad", "t": "ry", "u": "yi",
    "v": "cb", "w": "qe", "x": "zc", "y": "tu", "z": "x",
}


def _leet_word(word: str, rng: random.Random) -> str:
    chars = [LEET.get(c.lower(), c) if c.lower() in LEET and rng.random() < 0.6 else c
             for c in word]
    if "".join(chars) == word:  # force at least one substitution when possible
        idx = [i for i, c in enumerate(word) if c.lower() in LEET]
        if idx:
            i = rng.choice(idx)
            chars[i] = LEET[word[i].lower()]
    return "".join(chars)


def _typo_word(word: str, rng: random.Random) -> str:
    if len(word) < 3:
        return word
    i = rng.randrange(len(word))
    op = rng.choice(["delete", "swap", "duplicate", "neighbour"])
    if op == "delete":
        return word[:i] + word[i + 1:]
    if op == "swap" and i < len(word) - 1:
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "duplicate":
        return word[:i] + word[i] + word[i:]
    c = word[i].lower()
    if c in KEYBOARD_NEIGHBOURS:
        return word[:i] + rng.choice(KEYBOARD_NEIGHBOURS[c]) + word[i + 1:]
    return word


def perturb_text(text: str, kind: str, rate: float, rng: random.Random) -> str:
    """Perturb a fraction `rate` of alphabetic words (length >= 3).

    kind: "leet", "typo" or "mixed" (each selected word gets one of the two).
    """
    words = text.split(" ")
    out = []
    for w in words:
        if len(w) >= 3 and w.isalpha() and rng.random() < rate:
            k = kind if kind != "mixed" else rng.choice(["leet", "typo"])
            w = _leet_word(w, rng) if k == "leet" else _typo_word(w, rng)
        out.append(w)
    return " ".join(out)
