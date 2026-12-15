"""Produce every table and figure used in the report from the saved run logs.

    python -m src.analysis
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve

from .data_loader import load_raw, load_split
from .evaluate import compute_metrics, plot_confusion
from .preprocessing import tokenize
from .utils import load_json, load_yaml, resolve, save_json

PLOTS = resolve("outputs/plots")
RES = resolve("outputs/results")
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})

EXP_ORDER = ["B", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"]
SHORT = {"B": "Baseline", "E1": "E1 lr 1e-4", "E2": "E2 lr 1e-2", "E3": "E3 batch 128",
         "E4": "E4 SGD", "E5": "E5 class weights", "E6": "E6 GloVe", "E7": "E7 TextCNN",
         "E8": "E8 Transformer", "E9": "E9 augmentation", "R0": "R0 TF-IDF+LR"}


def history(exp, seed=42):
    return pd.DataFrame(load_json(resolve(f"outputs/logs/{exp}/seed{seed}/run.json"))["history"])


def eda():
    raw = load_raw("data/raw/sms.tsv")
    dedup = raw.drop_duplicates("text")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax = axes[0]
    cats = ["ham", "spam"]
    x = np.arange(2)
    before = [int((raw.label == c).sum()) for c in cats]
    after = [int((dedup.label == c).sum()) for c in cats]
    ax.bar(x - 0.19, before, 0.36, color="#9dc8f7", label="raw (5,574)")
    ax.bar(x + 0.19, after, 0.36, color=BLUE, label="after de-dup (5,171)")
    for i in range(2):
        ax.text(x[i] - 0.19, before[i] + 60, f"{before[i]:,}", ha="center", fontsize=8, color=INK2)
        ax.text(x[i] + 0.19, after[i] + 60, f"{after[i]:,}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, cats)
    ax.set_ylabel("messages")
    ax.set_title("Class distribution")
    ax.set_ylim(0, 6200)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    lens = dedup.text.map(lambda t: len(tokenize(t)))
    bins = np.arange(0, 80, 3)
    ax.hist(lens[dedup.label == "ham"].clip(upper=78), bins=bins, color=BLUE, alpha=0.85, label="ham")
    ax.hist(lens[dedup.label == "spam"].clip(upper=78), bins=bins, color=ORANGE, alpha=0.85, label="spam")
    ax.axvline(64, color=INK2, lw=1, ls="--")
    ax.text(65, ax.get_ylim()[1] * 0.85, "max_len = 64", fontsize=8, color=INK2)
    ax.set_xlabel("tokens per message (clipped at 78)")
    ax.set_ylabel("messages")
    ax.set_title("Message length after tokenisation")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "eda_distribution.png")
    plt.close(fig)
    stats = {
        "raw": len(raw), "dedup": len(dedup), "dup_removed": len(raw) - len(dedup),
        "spam_share": float((dedup.label == "spam").mean()),
        "tokens_ham_mean": float(lens[dedup.label == "ham"].mean()),
        "tokens_spam_mean": float(lens[dedup.label == "spam"].mean()),
        "tokens_p99": float(lens.quantile(0.99)), "coverage_64": float((lens <= 64).mean()),
    }
    save_json(stats, RES / "eda_stats.json")


def curves(exp, seed=42, path=None, title=None):
    h = history(exp, seed)
    best = int(h.loc[h.val_loss.idxmin(), "epoch"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for ax, (tr, va, lab) in zip(axes, [("train_loss", "val_loss", "BCE loss"),
                                        ("train_f1", "val_f1", "F1 (spam)")]):
        ax.plot(h.epoch, h[tr], color=BLUE, lw=2, label="train")
        ax.plot(h.epoch, h[va], color=ORANGE, lw=2, label="validation")
        ax.axvline(best, color=INK2, lw=1, ls=":")
        ax.set_xlabel("epoch")
        ax.set_ylabel(lab)
        ax.set_xticks(range(0, len(h) + 1, 5))
    late = best > 0.6 * len(h)
    axes[0].text(best + (-0.4 if late else 0.4), axes[0].get_ylim()[1] * 0.92,
                 f"best val loss\n(epoch {best})", fontsize=7.5, color=INK2, va="top",
                 ha="right" if late else "left")
    axes[0].legend(fontsize=8, loc="center left" if late else "center right")
    fig.suptitle(title or SHORT.get(exp, exp), fontsize=10, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path or PLOTS / f"curves_{exp}.png")
    plt.close(fig)


def val_loss_overview(exps, path, title):
    colors = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    for c, exp in zip(colors, exps):
        h = history(exp)
        ax.plot(h.epoch, h.val_loss, color=c, lw=2, label=SHORT[exp])
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation BCE loss")
    ax.set_title(title, loc="left")
    ax.set_ylim(0, 0.56)
    ax.set_xticks(range(0, 21, 2))
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def grad_norms():
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for exp, c in [("E1", AQUA), ("B", BLUE), ("E2", ORANGE)]:
        h = history(exp)
        ax.plot(h.epoch, h.grad_norm_mean, color=c, lw=2, label=SHORT[exp])
    ax.set_xlabel("epoch")
    ax.set_ylabel("mean gradient norm (pre-clip)")
    ax.set_title("Gradient norm per epoch", loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "grad_norms.png")
    plt.close(fig)


def summary_table(runs: pd.DataFrame, classical: dict) -> pd.DataFrame:
    metrics = ["val_f1", "test_accuracy", "test_precision", "test_recall", "test_f1",
               "test_fpr", "test_pr_auc", "best_epoch", "train_time_s"]
    g = runs.groupby("exp")
    mean, std = g[metrics].mean(), g[metrics].std()
    out = []
    for exp in [e for e in EXP_ORDER if e in mean.index]:
        row = {"exp": exp, "name": runs[runs.exp == exp].name.iloc[0],
               "variable": runs[runs.exp == exp].variable.iloc[0],
               "params": int(runs[runs.exp == exp].params_total.iloc[0]),
               "trainable": int(runs[runs.exp == exp].params_trainable.iloc[0]),
               "n_seeds": int(g.size()[exp])}
        for m in metrics:
            row[m] = mean.loc[exp, m]
            row[m + "_std"] = std.loc[exp, m]
        out.append(row)
    c = classical
    out.append({"exp": "R0", "name": c["name"], "variable": "non-DL reference",
                "params": c["params_total"], "trainable": c["params_total"], "n_seeds": 1,
                "val_f1": c["val_f1"], "test_accuracy": c["test_accuracy"],
                "test_precision": c["test_precision"], "test_recall": c["test_recall"],
                "test_f1": c["test_f1"], "test_fpr": c["test_fpr"], "test_pr_auc": c["test_pr_auc"],
                "train_time_s": c["train_time_s"]})
    df = pd.DataFrame(out)
    df.to_csv(RES / "summary.csv", index=False)
    return df


def f1_bars(summary: pd.DataFrame, deployed: str | None = None):
    df = summary[summary.exp != "R0"].copy()
    r0 = summary[summary.exp == "R0"].iloc[0]
    lo, hi = 0.88, 0.985
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    y = np.arange(len(df))
    colors = [BLUE if e == deployed else (INK2 if e == "B" else "#9dc8f7") for e in df.exp]
    vals = df.test_f1.clip(lower=lo)
    ax.barh(y, vals - lo, left=lo, xerr=df.test_f1_std.where(df.test_f1 > lo), color=colors,
            height=0.62, error_kw={"ecolor": INK, "lw": 1, "capsize": 2})
    ax.axvline(r0.test_f1, color=ORANGE, lw=1.5, ls="--")
    ax.text(r0.test_f1 + 0.001, -0.75, f"TF-IDF + LR ({r0.test_f1:.3f})", color=INK2, fontsize=8)
    for yi, (e, m) in enumerate(zip(df.exp, df.test_f1)):
        txt = f"{m:.3f}" if m > lo else f"{m:.3f}  (never left the all-ham solution)"
        ax.text(lo + 0.0015, yi, txt, va="center", fontsize=7.5,
                color="white" if e in (deployed, "B") and m > lo else INK)
    ax.set_yticks(y, [SHORT[e] + (" (deployed)" if e == deployed else "") for e in df.exp])
    ax.invert_yaxis()
    ax.set_ylim(len(df) - 0.4, -1.1)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("test F1 for the spam class (mean ± std over 3 seeds; axis starts at 0.88)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(PLOTS / "test_f1_comparison.png")
    plt.close(fig)


def robustness_plot(exps):
    """Recall and F1 of each model as obfuscation severity grows (mean over seeds)."""
    rob = pd.read_csv(RES / "robustness_runs.csv")
    agg = rob.groupby(["exp", "condition"])[["f1", "recall", "precision", "fpr"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(RES / "robustness_summary.csv", index=False)
    conds = ["clean", "mixed", "mixed_50", "mixed_100"]
    labels = ["clean", "25%", "50%", "100%"]
    colors = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, metric, title in [(axes[0], "recall", "Recall (spam caught)"), (axes[1], "f1", "F1 (spam)")]:
        for e, c in zip(exps, colors):
            vals = [agg.loc[(e, k), f"{metric}_mean"] for k in conds]
            ax.plot(range(4), vals, color=c, lw=2, marker="o", ms=4, label=SHORT[e])
        ax.set_xticks(range(4), labels)
        ax.set_xlabel("share of eligible words obfuscated")
        ax.set_title(title, loc="left")
    axes[0].set_ylim(0.84, 0.98)
    axes[1].set_ylim(0.88, 0.98)
    axes[1].legend(fontsize=7, loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(PLOTS / "robustness.png")
    plt.close(fig)


def threshold_plot(final_exp, seed):
    """Precision/recall/F1 vs threshold on the VALIDATION set of the final model."""
    from .data_loader import make_loader
    from .evaluate import predict_proba
    from .train import load_checkpoint

    model, vocab, ckpt = load_checkpoint(f"outputs/models/{final_exp}_seed{seed}.pt")
    val = load_split("data/processed", "val")
    y, p, _ = predict_proba(model, make_loader(val, vocab, ckpt["max_len"], 256, False))
    ths = np.round(np.arange(0.05, 0.96, 0.05), 2)
    rows = [{"threshold": t, **{k: v for k, v in compute_metrics(y, p, t).items()
                                if k in ("precision", "recall", "f1", "fpr")}} for t in ths]
    df = pd.DataFrame(rows)
    df.to_csv(RES / "threshold_sweep_val.csv", index=False)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.plot(df.threshold, df.precision, color=BLUE, lw=2, label="precision")
    ax.plot(df.threshold, df.recall, color=ORANGE, lw=2, label="recall")
    ax.plot(df.threshold, df.f1, color=INK, lw=1.5, ls="--", label="F1")
    ax.axvline(0.5, color=INK2, lw=1, ls=":")
    ax.set_xlabel("decision threshold")
    ax.set_ylabel("validation score")
    ax.set_ylim(0.7, 1.01)
    ax.set_title("Threshold trade-off (validation)", loc="left")
    ax.legend(fontsize=8, loc="lower center")
    fig.tight_layout()
    fig.savefig(PLOTS / "threshold_sweep.png")
    plt.close(fig)
    return df


def main(final_exp: str | None = None):
    PLOTS.mkdir(parents=True, exist_ok=True)
    eda()
    runs = pd.read_csv(RES / "runs.csv")
    classical = load_json(RES / "classical_baseline.json")
    summary = summary_table(runs, classical)
    f1_bars(summary, final_exp)
    for exp in summary.exp:
        if exp != "R0":
            curves(exp)
    val_loss_overview(["B", "E1", "E2", "E3", "E4", "E5"], PLOTS / "val_loss_training_config.png",
                      "Validation loss: training-configuration scenarios")
    val_loss_overview(["B", "E6", "E7", "E8", "E9"], PLOTS / "val_loss_model_data.png",
                      "Validation loss: representation, architecture and data scenarios")
    grad_norms()

    # confusion matrices (seed 42) for baseline, classical reference and the final model
    for exp in ["B"] + ([final_exp] if final_exp else []):
        pred = pd.read_csv(resolve(f"outputs/logs/{exp}/seed42/test_predictions.csv"))
        cm = confusion_matrix(pred.y, (pred.prob >= 0.5).astype(int))
        plot_confusion(cm, f"{SHORT[exp]} (seed 42)", PLOTS / f"confusion_{exp}.png")
    pred = pd.read_csv(resolve("outputs/logs/R0_test_predictions.csv"))
    plot_confusion(confusion_matrix(pred.y, (pred.prob >= 0.5).astype(int)),
                   "TF-IDF + LR", PLOTS / "confusion_R0.png")
    if (RES / "robustness_runs.csv").exists():
        robustness_plot(["E2", "B", "E6", "E7", "E9", "R0"])
    print(summary[["exp", "val_f1", "test_f1", "test_f1_std", "test_precision", "test_recall",
                   "test_fpr", "best_epoch", "train_time_s", "params"]].round(4).to_string())


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else None)
