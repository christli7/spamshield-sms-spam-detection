"""Metrics, prediction helpers and evaluation plots. Spam is the positive class."""
from __future__ import annotations

import time

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)


def compute_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    y_pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "fpr": fp / max(1, fp + tn),  # share of legitimate SMS wrongly flagged
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, prob)
        out["pr_auc"] = average_precision_score(y_true, prob)
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in out.items()}


@torch.no_grad()
def predict_proba(model: torch.nn.Module, loader) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (labels, spam probabilities, mean BCE loss) for a DataLoader."""
    model.eval()
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="sum")
    ys, ps, total = [], [], 0.0
    for ids, y in loader:
        logits = model(ids)
        total += loss_fn(logits, y).item()
        ys.append(y.numpy())
        ps.append(torch.sigmoid(logits).numpy())
    y = np.concatenate(ys)
    return y, np.concatenate(ps), total / len(y)


@torch.no_grad()
def measure_latency(model, vocab, texts, max_len: int, n: int = 200) -> dict:
    """Single-message CPU latency, including tokenisation (what a user waits for)."""
    from .preprocessing import tokenize

    model.eval()
    texts = list(texts)[:n]
    for t in texts[:10]:  # warm-up
        model(torch.tensor([vocab.encode(tokenize(t), max_len)]))
    times = []
    for t in texts:
        start = time.perf_counter()
        ids = torch.tensor([vocab.encode(tokenize(t), max_len)])
        torch.sigmoid(model(ids))
        times.append((time.perf_counter() - start) * 1000)
    return {"latency_ms_mean": float(np.mean(times)), "latency_ms_p95": float(np.percentile(times, 95))}


def plot_confusion(cm, title: str, path, labels=("ham", "spam")) -> None:
    # imported here so the Streamlit app (which never plots) does not need matplotlib
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.6, 3.2), dpi=160)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i][j]}", ha="center", va="center", fontsize=12,
                    color="white" if cm[i][j] > np.max(cm) / 2 else "#1f2937")
    ax.set_xticks([0, 1], [f"pred {l}" for l in labels])
    ax.set_yticks([0, 1], [f"true {l}" for l in labels])
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
