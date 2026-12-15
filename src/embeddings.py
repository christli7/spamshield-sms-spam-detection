"""Pretrained GloVe word vectors (Pennington et al., 2014) for the transfer-learning experiment.

GloVe 100-d was trained on Wikipedia 2014 + Gigaword 5 (6B tokens, 400k-word vocab).
Download with `python scripts/download_glove.py` (fetched from the gensim-data GitHub release).
"""
from __future__ import annotations

import gzip

import numpy as np

from .preprocessing import Vocab
from .utils import resolve

# our type tokens have no GloVe entry; initialise them from a semantically close word
SPECIAL_ALIASES = {"xxurl": "website", "xxphone": "phone", "xxnum": "number", "xxemail": "email"}


def load_glove_matrix(path: str, vocab: Vocab, dim: int = 100, seed: int = 0):
    """Return (matrix [V, dim], coverage) aligned with `vocab`. OOV rows ~ N(0, std(GloVe))."""
    wanted = {w: i for i, w in enumerate(vocab.itos)}
    alias_rev = {v: k for k, v in SPECIAL_ALIASES.items()}
    found = {}
    with gzip.open(resolve(path), "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) != dim + 1:
                continue  # header line in gensim-data files
            word = parts[0]
            if word in wanted or word in alias_rev:
                vec = np.asarray(parts[1:], dtype=np.float32)
                if word in wanted:
                    found[word] = vec
                if word in alias_rev:
                    found[alias_rev[word]] = vec
    rng = np.random.default_rng(seed)
    std = float(np.std(np.stack(list(found.values())))) if found else 0.1
    matrix = rng.normal(0.0, std, size=(len(vocab), dim)).astype(np.float32)
    hits = 0
    for word, idx in wanted.items():
        if word in found:
            matrix[idx] = found[word]
            hits += 1
    matrix[vocab.pad_idx] = 0.0
    coverage = hits / max(1, len(vocab) - 2)
    return matrix, coverage
