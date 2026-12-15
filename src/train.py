"""Training pipeline: one call = one (experiment, seed) run.

Usage:
    python -m src.train --exp B --seed 42          # baseline
    python -m src.train --exp E6 --seed 42 --save  # TextCNN, keep checkpoint
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .data_loader import load_split, make_loader
from .embeddings import load_glove_matrix
from .evaluate import compute_metrics, predict_proba
from .model import build_model
from .preprocessing import Vocab, tokenize
from .utils import count_parameters, deep_update, load_yaml, resolve, save_json, set_seed


def get_config(exp_id: str, base_path="config/config.yaml", exp_path="config/experiments.yaml"):
    base = load_yaml(resolve(base_path))
    experiments = load_yaml(resolve(exp_path))["experiments"]
    if exp_id not in experiments:
        raise KeyError(f"Unknown experiment {exp_id}; choose from {list(experiments)}")
    exp = experiments[exp_id]
    cfg = deep_update(base, exp.get("overrides", {}))
    cfg["experiment"] = {"id": exp_id, "name": exp["name"], "variable": exp["variable"]}
    return cfg


def make_optimizer(params, train_cfg: dict):
    name = train_cfg["optimizer"].lower()
    lr, wd = float(train_cfg["lr"]), float(train_cfg.get("weight_decay", 0.0))
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=float(train_cfg.get("momentum", 0.9)),
                               weight_decay=wd)
    raise ValueError(f"Unknown optimizer {name}")


def run(cfg: dict, seed: int, save_model: bool = True, verbose: bool = True) -> dict:
    set_seed(seed)
    torch.set_num_threads(cfg.get("threads", 2))
    dcfg, mcfg, tcfg = cfg["data"], cfg["model"], cfg["train"]
    exp_id = cfg["experiment"]["id"]

    train_df = load_split(dcfg["processed_dir"], "train")
    val_df = load_split(dcfg["processed_dir"], "val")
    test_df = load_split(dcfg["processed_dir"], "test")

    vocab = Vocab.build((tokenize(t) for t in train_df["text"]), min_freq=dcfg["min_freq"])
    emb_weights, coverage = None, None
    if mcfg.get("pretrained_embeddings"):
        emb_weights, coverage = load_glove_matrix(mcfg["pretrained_embeddings"], vocab,
                                                  dim=mcfg["embed_dim"], seed=seed)
    model = build_model(mcfg, len(vocab), vocab.pad_idx, dcfg["max_len"], emb_weights)

    bs = tcfg["batch_size"]
    train_loader = make_loader(train_df, vocab, dcfg["max_len"], bs, shuffle=True,
                               augment=tcfg.get("augment", False), seed=seed)
    train_eval_loader = make_loader(train_df, vocab, dcfg["max_len"], 256, shuffle=False)
    val_loader = make_loader(val_df, vocab, dcfg["max_len"], 256, shuffle=False)
    test_loader = make_loader(test_df, vocab, dcfg["max_len"], 256, shuffle=False)

    pos_weight = None
    if tcfg.get("class_weight"):
        n_pos = int(train_df["y"].sum())
        pos_weight = torch.tensor((len(train_df) - n_pos) / n_pos)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = make_optimizer([p for p in model.parameters() if p.requires_grad], tcfg)
    threshold = float(tcfg.get("threshold", 0.5))

    history, best_state, best_val_loss, best_epoch = [], None, float("inf"), 0
    t_start = time.perf_counter()
    for epoch in range(1, tcfg["epochs"] + 1):
        model.train()
        t0, grad_norms, obj_losses = time.perf_counter(), [], []
        for ids, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(ids), y)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("grad_clip", 1.0))
            grad_norms.append(float(gn))
            optimizer.step()
            obj_losses.append(loss.item())
        epoch_time = time.perf_counter() - t0

        # evaluate in eval mode (no dropout / no augmentation) so curves are comparable
        ytr, ptr, tr_loss = predict_proba(model, train_eval_loader)
        yva, pva, va_loss = predict_proba(model, val_loader)
        mtr, mva = compute_metrics(ytr, ptr, threshold), compute_metrics(yva, pva, threshold)
        history.append({
            "epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
            "train_objective": float(np.mean(obj_losses)),
            "train_acc": mtr["accuracy"], "val_acc": mva["accuracy"],
            "train_f1": mtr["f1"], "val_f1": mva["f1"],
            "val_precision": mva["precision"], "val_recall": mva["recall"],
            "grad_norm_mean": float(np.mean(grad_norms)), "grad_norm_max": float(np.max(grad_norms)),
            "epoch_time_s": epoch_time,
        })
        if va_loss < best_val_loss:
            best_val_loss, best_epoch = va_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        if verbose:
            print(f"[{exp_id} s{seed}] ep {epoch:02d} train_loss {tr_loss:.4f} val_loss {va_loss:.4f} "
                  f"train_f1 {mtr['f1']:.3f} val_f1 {mva['f1']:.3f} gn {np.mean(grad_norms):.2f} "
                  f"({epoch_time:.1f}s)", flush=True)
    train_time = time.perf_counter() - t_start

    model.load_state_dict(best_state)
    yva, pva, va_loss = predict_proba(model, val_loader)
    yte, pte, te_loss = predict_proba(model, test_loader)
    val_m, test_m = compute_metrics(yva, pva, threshold), compute_metrics(yte, pte, threshold)

    result = {
        "exp": exp_id, "name": cfg["experiment"]["name"], "variable": cfg["experiment"]["variable"],
        "seed": seed, "arch": mcfg["arch"], "vocab_size": len(vocab),
        "params_total": count_parameters(model),
        "params_trainable": count_parameters(model, trainable_only=True),
        "best_epoch": best_epoch, "train_time_s": train_time,
        "glove_coverage": coverage,
        **{f"val_{k}": v for k, v in val_m.items()}, "val_loss": va_loss,
        **{f"test_{k}": v for k, v in test_m.items()}, "test_loss": te_loss,
    }

    log_dir = resolve(f"outputs/logs/{exp_id}/seed{seed}")
    save_json({"config": cfg, "history": history, "result": result}, log_dir / "run.json")
    pd.DataFrame({"text": test_df["text"], "y": yte.astype(int), "prob": pte}).to_csv(
        log_dir / "test_predictions.csv", index=False)
    if save_model:
        ckpt = {"state_dict": model.state_dict(), "config": cfg, "vocab": vocab.to_dict(),
                "max_len": dcfg["max_len"], "threshold": threshold, "result": result}
        path = resolve(f"outputs/models/{exp_id}_seed{seed}.pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, path)
    if verbose:
        print(f"[{exp_id} s{seed}] best epoch {best_epoch} | test F1 {test_m['f1']:.4f} "
              f"P {test_m['precision']:.4f} R {test_m['recall']:.4f} FPR {test_m['fpr']:.4f} "
              f"| {train_time:.0f}s", flush=True)
    return result


def load_checkpoint(path):
    """Rebuild a trained model + vocab from a checkpoint (used by evaluation and the app)."""
    ckpt = torch.load(resolve(path), map_location="cpu", weights_only=False)
    vocab = Vocab.from_dict(ckpt["vocab"])
    model = build_model(ckpt["config"]["model"], len(vocab), vocab.pad_idx, ckpt["max_len"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, vocab, ckpt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="B")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    run(get_config(args.exp), args.seed, save_model=not args.no_save)
