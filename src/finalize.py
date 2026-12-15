"""Select the deployed model and produce its evaluation artefacts.

Selection uses VALIDATION data only:
  1. scenario with the highest mean validation F1 over the three seeds;
  2. within that scenario, the seed with the highest validation F1 (ties -> lower val loss).
The test set is only used afterwards to report performance.

    python -m src.finalize            # automatic selection
    python -m src.finalize E6         # force a scenario
"""
from __future__ import annotations

import shutil
import sys

import pandas as pd
from sklearn.metrics import confusion_matrix

from .analysis import SHORT, threshold_plot
from .evaluate import plot_confusion
from .utils import load_json, resolve, save_json

DISPLAY = {"bilstm": "BiLSTM", "textcnn": "TextCNN", "transformer": "Transformer encoder"}


def main(force: str | None = None):
    runs = pd.read_csv(resolve("outputs/results/runs.csv"))
    means = runs.groupby("exp")[["val_f1", "val_loss"]].mean().sort_values("val_f1", ascending=False)
    exp = force or means.index[0]
    cand = runs[runs.exp == exp].sort_values(["val_f1", "val_loss"], ascending=[False, True])
    seed = int(cand.iloc[0]["seed"])
    row = cand.iloc[0].to_dict()

    shutil.copy(resolve(f"outputs/models/{exp}_seed{seed}.pt"), resolve("outputs/models/final_model.pt"))
    pred = pd.read_csv(resolve(f"outputs/logs/{exp}/seed{seed}/test_predictions.csv"))
    cm = confusion_matrix(pred.y, (pred.prob >= 0.5).astype(int))
    plot_confusion(cm, f"Final model: {SHORT[exp]} (seed {seed})", resolve("outputs/plots/confusion_final.png"))

    errors = pred[(pred.prob >= 0.5).astype(int) != pred.y].copy()
    errors["type"] = ["FP (ham→spam)" if y == 0 else "FN (spam→ham)" for y in errors.y]
    errors = errors.sort_values(["type", "prob"], ascending=[True, False])
    errors[["type", "prob", "text"]].round(4).to_csv(resolve("outputs/results/error_analysis.csv"), index=False)

    sweep = threshold_plot(exp, seed)
    arch = load_json(resolve(f"outputs/logs/{exp}/seed{seed}/run.json"))["config"]["model"]["arch"]
    card = {
        "exp": exp, "seed": seed, "name": row["name"], "arch": arch,
        "display_name": f"{DISPLAY[arch]} ({SHORT[exp]})",
        "selection_rule": "highest mean validation F1 over 3 seeds, then best-validation seed",
        "val_f1_mean_by_exp": means["val_f1"].round(4).to_dict(),
        "confusion_matrix": "outputs/plots/confusion_final.png",
        **{k: row[k] for k in row if k.startswith(("test_", "val_")) or k in
           ("params_total", "params_trainable", "best_epoch", "train_time_s", "vocab_size")},
    }
    save_json(card, resolve("outputs/results/final_model_card.json"))
    print(f"final model: {exp} seed {seed} | val F1 {row['val_f1']:.4f} | test F1 {row['test_f1']:.4f} "
          f"P {row['test_precision']:.4f} R {row['test_recall']:.4f} FPR {row['test_fpr']:.4f}")
    print(f"{len(errors)} test errors written; threshold sweep:\n{sweep.round(3).to_string(index=False)}")
    return exp, seed


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
