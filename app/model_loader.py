"""Load the trained model and run inference + word-level explanations for the app."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import tokenize  # noqa: E402
from src.train import load_checkpoint  # noqa: E402

FINAL_MODEL = ROOT / "outputs/models/final_model.pt"
BASELINE_MODEL = ROOT / "outputs/models/tfidf_logreg.joblib"

DISPLAY = {"xxurl": "[link]", "xxphone": "[phone no.]", "xxnum": "[number]",
           "xxemail": "[email]"}


class SpamDetector:
    def __init__(self, path: Path = FINAL_MODEL):
        torch.set_num_threads(1)
        self.model, self.vocab, self.ckpt = load_checkpoint(path)
        self.max_len = self.ckpt["max_len"]
        self.threshold = float(self.ckpt.get("threshold", 0.5))
        self.info = self.ckpt["result"]
        self.config = self.ckpt["config"]

    def _encode(self, tokens):
        return self.vocab.encode(tokens, self.max_len)

    @torch.no_grad()
    def _logits(self, id_lists) -> np.ndarray:
        width = max(len(x) for x in id_lists)
        batch = torch.full((len(id_lists), width), self.vocab.pad_idx, dtype=torch.long)
        for i, ids in enumerate(id_lists):
            batch[i, : len(ids)] = torch.tensor(ids)
        return self.model(batch).numpy()

    def _probs(self, id_lists) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self._logits(id_lists)))

    def predict(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            chunk = [self._encode(tokenize(t)) for t in texts[i:i + batch_size]]
            out.append(self._probs(chunk))
        return np.concatenate(out) if out else np.array([])

    def explain(self, text: str) -> tuple[float, list[tuple[str, float, bool]]]:
        """Leave-one-out (occlusion) importance: how much the spam log-odds drop when a
        single word is removed. Positive = the word pushes towards spam. Log-odds are used
        instead of probabilities because probabilities saturate near 0/1, which would make
        every word look unimportant for very confident predictions.
        Returns (probability, [(display_token, importance, known_word), ...])."""
        tokens = tokenize(text)[: self.max_len]
        if not tokens:
            return float(self._probs([[self.vocab.unk_idx]])[0]), []
        full = self._encode(tokens)
        variants = [full] + [full[:i] + full[i + 1:] or [self.vocab.unk_idx]
                             for i in range(len(full))]
        logits = self._logits(variants)
        prob = float(1.0 / (1.0 + np.exp(-logits[0])))
        expl = [(DISPLAY.get(tok, tok), float(logits[0] - lg), tok in self.vocab.stoi)
                for tok, lg in zip(tokens, logits[1:])]
        return prob, expl


class BaselineDetector:
    """TF-IDF + logistic regression reference model (for side-by-side comparison)."""

    def __init__(self, path: Path = BASELINE_MODEL):
        import joblib

        self.pipe = joblib.load(path)

    def predict(self, texts: list[str]) -> np.ndarray:
        return self.pipe.predict_proba(list(texts))[:, 1]
