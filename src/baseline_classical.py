"""Non-deep-learning reference: TF-IDF (word 1-2 grams) + logistic regression.

Answers the question "is deep learning actually needed here?". Uses the same
cleaning/tokeniser and the same split as the neural models. C is tuned on the
validation set only.

    python -m src.baseline_classical
"""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .data_loader import load_split
from .evaluate import compute_metrics
from .preprocessing import tokenize
from .utils import load_yaml, resolve, save_json


def build_pipeline(C: float) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                  ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("lr", LogisticRegression(C=C, max_iter=2000)),
    ])


def main():
    cfg = load_yaml(resolve("config/config.yaml"))
    pdir = cfg["data"]["processed_dir"]
    train, val, test = (load_split(pdir, s) for s in ("train", "val", "test"))

    # majority-class reference: always predicts "ham"
    majority = compute_metrics(test["y"], np.zeros(len(test)))

    search = {}
    for C in [0.1, 1.0, 10.0, 100.0]:
        pipe = build_pipeline(C).fit(train["text"], train["y"])
        search[C] = compute_metrics(val["y"], pipe.predict_proba(val["text"])[:, 1])["f1"]
    best_C = max(search, key=search.get)

    t0 = time.perf_counter()
    pipe = build_pipeline(best_C).fit(train["text"], train["y"])
    train_time = time.perf_counter() - t0
    p_val = pipe.predict_proba(val["text"])[:, 1]
    p_test = pipe.predict_proba(test["text"])[:, 1]

    t0 = time.perf_counter()
    for t in test["text"][:200]:
        pipe.predict_proba([t])
    latency = (time.perf_counter() - t0) / 200 * 1000

    n_features = len(pipe.named_steps["tfidf"].vocabulary_)
    result = {
        "exp": "R0", "name": "TF-IDF + Logistic Regression", "best_C": best_C,
        "val_f1_by_C": search, "n_features": n_features, "params_total": n_features + 1,
        "train_time_s": train_time, "latency_ms_mean": latency,
        **{f"val_{k}": v for k, v in compute_metrics(val["y"], p_val).items()},
        **{f"test_{k}": v for k, v in compute_metrics(test["y"], p_test).items()},
        "majority_test": majority,
    }
    save_json(result, resolve("outputs/results/classical_baseline.json"))
    pd.DataFrame({"text": test["text"], "y": test["y"], "prob": p_test}).to_csv(
        resolve("outputs/logs/R0_test_predictions.csv"), index=False)
    joblib.dump(pipe, resolve("outputs/models/tfidf_logreg.joblib"))
    print({k: result[k] for k in ["best_C", "test_f1", "test_precision", "test_recall",
                                  "test_fpr", "train_time_s", "latency_ms_mean"]})
    print("majority-class test accuracy:", majority["accuracy"], "F1:", majority["f1"])


if __name__ == "__main__":
    main()
