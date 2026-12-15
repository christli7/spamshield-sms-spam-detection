"""Draw the system-architecture and model-architecture diagrams used in the report/slides.

    python -m src.diagrams
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .utils import resolve

INK, INK2 = "#191919", "#555555"
BLUE_F, BLUE_E = "#e3effc", "#257de0"
ORANGE_F, ORANGE_E = "#fde9de", "#f47230"
GREEN_F, GREEN_E = "#e0f5ee", "#00936f"
GREY_F, GREY_E = "#f2f2f2", "#9a9a9a"


def box(ax, x, y, w, h, title, sub=None, fc=BLUE_F, ec=BLUE_E, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fc, ec=ec, lw=1.4))
    if sub:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=fs,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=fs - 1.8,
                color=INK2, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs,
                fontweight="bold", color=INK)


def arrow(ax, x1, y1, x2, y2, color=INK2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11,
                                 color=color, lw=1.3, linestyle=ls))


def system_diagram(model_name="BiLSTM"):
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    # lanes
    ax.add_patch(FancyBboxPatch((0.1, 2.45), 9.8, 2.05, boxstyle="round,pad=0,rounding_size=0.05",
                                fc="#fafafa", ec="#dddddd", lw=1))
    ax.add_patch(FancyBboxPatch((0.1, 0.1), 9.8, 2.15, boxstyle="round,pad=0,rounding_size=0.05",
                                fc="#fafafa", ec="#dddddd", lw=1))
    ax.text(0.25, 4.3, "OFFLINE — training & experiments (src/, config/)", fontsize=9,
            fontweight="bold", color=BLUE_E)
    ax.text(0.25, 2.0, "ONLINE — Streamlit application (app/)", fontsize=9, fontweight="bold",
            color=ORANGE_E)
    y = 2.75
    h = 1.2
    items = [("UCI SMS Spam\nCollection", "5,574 msgs\n(data/raw)"),
             ("Prepare data", "de-dup, stratified\n70/15/15 split"),
             ("Preprocess", "clean, type tokens,\ntokenise, vocab"),
             ("Train B, E1–E9", "PyTorch, 3 seeds,\nbest val-loss ckpt"),
             ("Evaluate", "test metrics, errors,\nrobustness, latency"),
             ("Select model", "val F1 + cost\n→ final_model.pt")]
    w, gap = 1.42, 0.2
    for i, (t, s) in enumerate(items):
        x = 0.3 + i * (w + gap)
        box(ax, x, y, w, h, t, s, fs=8.6)
        if i:
            arrow(ax, x - gap + 0.02, y + h / 2, x - 0.02, y + h / 2)
    # online lane
    y2, h2 = 0.45, 1.2
    on = [("User", "pastes SMS or\nuploads CSV", GREY_F, GREY_E),
          ("Preprocess", "same tokenizer +\nsaved vocabulary", ORANGE_F, ORANGE_E),
          ("Model inference", f"{model_name} → sigmoid\n(CPU, ~ms)", ORANGE_F, ORANGE_E),
          ("Decision", "probability ≥\nthreshold?", ORANGE_F, ORANGE_E),
          ("Explanation", "leave-one-word-out\nlog-odds", ORANGE_F, ORANGE_E),
          ("Output", "verdict, %, tips,\nCSV, feedback log", GREEN_F, GREEN_E)]
    for i, (t, s, fc, ec) in enumerate(on):
        x = 0.3 + i * (w + gap)
        box(ax, x, y2, w, h2, t, s, fc=fc, ec=ec, fs=8.6)
        if i:
            arrow(ax, x - gap + 0.02, y2 + h2 / 2, x - 0.02, y2 + h2 / 2)
    # deployment link
    xs = 0.3 + 5 * (w + gap) + w / 2
    xm = 0.3 + 2 * (w + gap) + w / 2
    arrow(ax, xs, y - 0.02, xm + 0.25, y2 + h2 + 0.02, color=BLUE_E, ls="--")
    ax.text(7.2, 2.33, "checkpoint: weights + vocab + config", fontsize=7.5, color=BLUE_E,
            ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1.5))
    fig.tight_layout()
    fig.savefig(resolve("outputs/plots/system_architecture.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def model_diagram():
    fig, ax = plt.subplots(figsize=(10, 2.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.5)
    ax.axis("off")
    layers = [("Input", "token ids\nB × T (T ≤ 64)", GREY_F, GREY_E),
              ("Embedding", "V × 100\n(random or GloVe)", BLUE_F, BLUE_E),
              ("Dropout 0.3", "", BLUE_F, BLUE_E),
              ("BiLSTM", "64 units × 2 dirs\nB × T × 128", BLUE_F, BLUE_E),
              ("Masked\nmax-pool", "over time\nB × 128", BLUE_F, BLUE_E),
              ("Dropout 0.3\n+ Linear", "128 → 1 logit", BLUE_F, BLUE_E),
              ("Sigmoid", "P(spam)\n≥ 0.5 → spam", GREEN_F, GREEN_E)]
    w, gap = 1.2, 0.2
    for i, (t, s, fc, ec) in enumerate(layers):
        x = 0.2 + i * (w + gap)
        box(ax, x, 0.55, w, 1.35, t, s or None, fc=fc, ec=ec, fs=8.6)
        if i:
            arrow(ax, x - gap + 0.02, 1.225, x - 0.02, 1.225)
    ax.text(5, 0.2, "Loss: binary cross-entropy with logits  ·  Optimizer: Adam (lr 1e-3)  ·  "
            "batch 32  ·  20 epochs, best validation-loss checkpoint  ·  grad-clip 1.0",
            ha="center", fontsize=8, color=INK2)
    ax.text(5, 2.25, "Baseline BiLSTM classifier (389k parameters; TextCNN and Transformer variants "
            "replace the BiLSTM + pooling block)", ha="center", fontsize=8.5, color=INK,
            fontweight="bold")
    fig.tight_layout()
    fig.savefig(resolve("outputs/plots/model_architecture.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    system_diagram(sys.argv[1] if len(sys.argv) > 1 else "BiLSTM")
    model_diagram()
    print("diagrams written")
