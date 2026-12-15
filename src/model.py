"""Model architectures. All map a padded batch of token ids (B, T) to one spam logit per message."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def _embedding(vocab_size, embed_dim, pad_idx, weights=None, freeze=False) -> nn.Embedding:
    emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
    if weights is not None:
        emb.weight.data.copy_(torch.as_tensor(np.asarray(weights), dtype=torch.float32))
        emb.weight.requires_grad = not freeze
    return emb


class BiLSTMClassifier(nn.Module):
    """Embedding -> bidirectional LSTM -> masked max-pool over time -> linear."""

    def __init__(self, vocab_size, embed_dim=100, hidden_dim=64, num_layers=1, dropout=0.3,
                 pad_idx=0, emb_weights=None, freeze_emb=False, **_):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = _embedding(vocab_size, embed_dim, pad_idx, emb_weights, freeze_emb)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden_dim, 1)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = ids != self.pad_idx
        lengths = mask.sum(1).clamp(min=1).cpu()
        x = self.dropout(self.embedding(ids))
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))
        out = out.masked_fill(~mask.unsqueeze(-1), -1e4)
        pooled = out.max(dim=1).values
        return self.fc(self.dropout(pooled)).squeeze(-1)


class TextCNN(nn.Module):
    """Kim (2014) CNN: parallel 1-D convolutions (n-gram detectors) + max-over-time pooling."""

    def __init__(self, vocab_size, embed_dim=100, num_filters=100, kernel_sizes=(3, 4, 5),
                 dropout=0.3, pad_idx=0, emb_weights=None, freeze_emb=False, **_):
        super().__init__()
        self.pad_idx = pad_idx
        self.min_len = max(kernel_sizes)
        self.embedding = _embedding(vocab_size, embed_dim, pad_idx, emb_weights, freeze_emb)
        self.convs = nn.ModuleList(nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), 1)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.size(1) < self.min_len:  # very short messages: pad up to the widest kernel
            pad = ids.new_full((ids.size(0), self.min_len - ids.size(1)), self.pad_idx)
            ids = torch.cat([ids, pad], dim=1)
        x = self.dropout(self.embedding(ids)).transpose(1, 2)  # (B, E, T)
        pooled = [torch.relu(conv(x)).max(dim=2).values for conv in self.convs]
        return self.fc(self.dropout(torch.cat(pooled, dim=1))).squeeze(-1)


class TransformerClassifier(nn.Module):
    """Small Transformer encoder trained from scratch: token + learned position embeddings,
    N self-attention layers, masked mean pooling, linear head."""

    def __init__(self, vocab_size, embed_dim=100, num_heads=4, num_layers=2, ff_dim=256,
                 dropout=0.3, max_len=64, pad_idx=0, emb_weights=None, freeze_emb=False, **_):
        super().__init__()
        self.pad_idx = pad_idx
        self.scale = math.sqrt(embed_dim)
        self.embedding = _embedding(vocab_size, embed_dim, pad_idx, emb_weights, freeze_emb)
        self.pos = nn.Embedding(max_len, embed_dim)
        layer = nn.TransformerEncoderLayer(embed_dim, num_heads, ff_dim, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embed_dim, 1)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = ids != self.pad_idx
        positions = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
        x = self.embedding(ids) * self.scale + self.pos(positions)
        x = self.encoder(self.dropout(x), src_key_padding_mask=~mask)
        x = self.norm(x)
        m = mask.unsqueeze(-1).float()
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.fc(self.dropout(pooled)).squeeze(-1)


ARCHITECTURES = {"bilstm": BiLSTMClassifier, "textcnn": TextCNN, "transformer": TransformerClassifier}


def build_model(model_cfg: dict, vocab_size: int, pad_idx: int, max_len: int,
                emb_weights=None) -> nn.Module:
    arch = model_cfg["arch"]
    kwargs = dict(model_cfg.get(arch, {}))
    kwargs.update(embed_dim=model_cfg["embed_dim"], dropout=model_cfg["dropout"],
                  freeze_emb=model_cfg.get("freeze_embeddings", False))
    if arch == "transformer":
        kwargs["max_len"] = max_len
    return ARCHITECTURES[arch](vocab_size, pad_idx=pad_idx, emb_weights=emb_weights, **kwargs)
