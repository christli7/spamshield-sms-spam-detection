"""Robustness and drift evaluation of trained checkpoints.

1. Perturbed test set: the same 776 held-out messages after character-level
   obfuscation (leetspeak, typos, both) applied to 25% of eligible words, plus
   a severity sweep of the mixed noise at 50% and 100% of eligible words. A fixed RNG seed
   makes every model see identical perturbed text.
2. Probe set: 24 author-written modern messages (data/probe) - qualitative only.
3. Latency: single-message CPU inference time incl. tokenisation.

    python -m src.robustness
"""
from __future__ import annotations

import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .data_loader import load_split, make_loader
from .evaluate import compute_metrics, measure_latency, predict_proba
from .perturb import perturb_text
from .train import load_checkpoint
from .utils import resolve, save_json

PERTURBATIONS = {"clean": None, "leet": ("leet", 0.25), "typo": ("typo", 0.25),
                 "mixed": ("mixed", 0.25), "mixed_50": ("mixed", 0.5), "mixed_100": ("mixed", 1.0)}


def perturbed_sets(test: pd.DataFrame, seed: int = 2026) -> dict[str, pd.DataFrame]:
    out = {}
    for name, spec in PERTURBATIONS.items():
        df = test.copy()
        if spec is not None:
            rng = random.Random(seed)
            df["text"] = [perturb_text(t, spec[0], spec[1], rng) for t in df["text"]]
        out[name] = df
    return out


def eval_torch(model, vocab, max_len, df) -> np.ndarray:
    loader = make_loader(df, vocab, max_len, 256, shuffle=False)
    _, prob, _ = predict_proba(model, loader)
    return prob


def main(exps=("B", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"), seeds=(42, 43, 44)):
    torch.set_num_threads(2)
    test = load_split("data/processed", "test")
    sets = perturbed_sets(test)
    probe = pd.read_csv(resolve("data/probe/probe_messages.csv"))
    pd.concat({k: v.head(8) for k, v in sets.items()}).to_csv(
        resolve("outputs/results/perturbation_examples.csv"))

    rows, probe_rows, latency = [], [], {}
    for exp in exps:
        for seed in seeds:
            path = resolve(f"outputs/models/{exp}_seed{seed}.pt")
            if not path.exists():
                continue
            model, vocab, ckpt = load_checkpoint(path)
            for name, df in sets.items():
                m = compute_metrics(df["y"], eval_torch(model, vocab, ckpt["max_len"], df))
                rows.append({"exp": exp, "seed": seed, "condition": name, **m})
            pp = eval_torch(model, vocab, ckpt["max_len"], probe)
            for (_, r), p in zip(probe.iterrows(), pp):
                probe_rows.append({"exp": exp, "seed": seed, "category": r["category"],
                                   "y": r["y"], "prob": float(p), "text": r["text"]})
            if seed == 42:
                latency[exp] = {**measure_latency(model, vocab, test["text"], ckpt["max_len"]),
                                "size_mb": Path(path).stat().st_size / 1e6}

    # classical reference
    pipe = joblib.load(resolve("outputs/models/tfidf_logreg.joblib"))
    for name, df in sets.items():
        m = compute_metrics(df["y"], pipe.predict_proba(df["text"])[:, 1])
        rows.append({"exp": "R0", "seed": 0, "condition": name, **m})
    for (_, r), p in zip(probe.iterrows(), pipe.predict_proba(probe["text"])[:, 1]):
        probe_rows.append({"exp": "R0", "seed": 0, "category": r["category"], "y": r["y"],
                           "prob": float(p), "text": r["text"]})
    latency["R0"] = {"size_mb": resolve("outputs/models/tfidf_logreg.joblib").stat().st_size / 1e6}

    pd.DataFrame(rows).to_csv(resolve("outputs/results/robustness_runs.csv"), index=False)
    pd.DataFrame(probe_rows).to_csv(resolve("outputs/results/probe_predictions.csv"), index=False)
    save_json(latency, resolve("outputs/results/latency.json"))
    summary = (pd.DataFrame(rows).groupby(["exp", "condition"])[["f1", "recall", "fpr"]]
               .mean().unstack("condition"))
    print(summary.round(3))


if __name__ == "__main__":
    main()
