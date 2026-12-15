"""Load, clean, de-duplicate, split and batch the SMS Spam Collection."""
from __future__ import annotations

import csv
import random
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .perturb import perturb_text
from .preprocessing import Vocab, tokenize
from .utils import resolve

LABEL2ID = {"ham": 0, "spam": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the tab-separated UCI file (label \\t message), no quoting."""
    df = pd.read_csv(resolve(path), sep="\t", header=None, names=["label", "text"],
                     quoting=csv.QUOTE_NONE, encoding="utf-8")
    df["text"] = df["text"].astype(str)
    return df


def prepare_splits(raw_path: str, out_dir: str, val_size: float, test_size: float,
                   seed: int = 42) -> dict:
    """De-duplicate exact repeats, then make one stratified train/val/test split.

    The split is written to disk once and re-used by every experiment so all
    scenarios are compared on identical data.
    """
    df = load_raw(raw_path)
    n_raw = len(df)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    df["y"] = df["label"].map(LABEL2ID)
    train_val, test = train_test_split(df, test_size=test_size, stratify=df["y"],
                                       random_state=seed)
    rel_val = val_size / (1.0 - test_size)
    train, val = train_test_split(train_val, test_size=rel_val, stratify=train_val["y"],
                                  random_state=seed)
    out = resolve(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[["label", "y", "text"]].to_csv(out / f"{name}.csv", index=False)
    return {"n_raw": n_raw, "n_dedup": len(df), "n_removed": n_raw - len(df),
            "train": len(train), "val": len(val), "test": len(test)}


def load_split(processed_dir: str, name: str) -> pd.DataFrame:
    return pd.read_csv(resolve(processed_dir) / f"{name}.csv", keep_default_na=False)


class SMSDataset(Dataset):
    """Tokenises messages; optionally applies random character noise (augmentation)."""

    def __init__(self, texts, labels, vocab: Vocab, max_len: int, augment: bool = False,
                 aug_prob: float = 0.5, aug_rate: float = 0.15, seed: int = 0):
        self.texts = list(texts)
        self.labels = list(labels)
        self.vocab = vocab
        self.max_len = max_len
        self.augment = augment
        self.aug_prob = aug_prob
        self.aug_rate = aug_rate
        self.rng = random.Random(seed)
        self.cached = [vocab.encode(tokenize(t), max_len) for t in self.texts]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        if self.augment and self.rng.random() < self.aug_prob:
            noisy = perturb_text(self.texts[idx], "mixed", self.aug_rate, self.rng)
            ids = self.vocab.encode(tokenize(noisy), self.max_len)
        else:
            ids = self.cached[idx]
        return ids, self.labels[idx]


def collate(batch, pad_idx: int = 0):
    """Dynamic padding: pad each batch only to its own longest message."""
    seqs, labels = zip(*batch)
    max_len = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), max_len), pad_idx, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return ids, torch.tensor(labels, dtype=torch.float32)


def make_loader(df: pd.DataFrame, vocab: Vocab, max_len: int, batch_size: int,
                shuffle: bool, augment: bool = False, seed: int = 0) -> DataLoader:
    ds = SMSDataset(df["text"], df["y"], vocab, max_len, augment=augment, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen,
                      collate_fn=lambda b: collate(b, vocab.pad_idx))
