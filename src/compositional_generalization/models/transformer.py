"""Configurable encoder with layer representations and explicit prediction heads."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class HeadConfig:
    layer: int
    num_classes: int
    readout: str = "cls"
    hidden_dim: int = 0


@dataclass(frozen=True)
class TransformerConfig:
    num_layers: int = 2
    embedding_dim: int = 64
    num_heads: int = 4
    feedforward_dim: int = 128
    max_length: int = 256
    positional_encoding: str = "sinusoidal"
    dropout: float = 0.1
    norm_first: bool = True
    causal: bool = False
    embedding_scale: float | None = None
    input_representation: str = "flat"

    def __post_init__(self):
        for name in ("num_layers", "embedding_dim", "num_heads", "feedforward_dim", "max_length"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.embedding_dim % self.num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads")
        if self.positional_encoding not in {"sinusoidal", "learned", "none"}:
            raise ValueError("positional_encoding must be sinusoidal, learned, or none")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if type(self.norm_first) is not bool or type(self.causal) is not bool:
            raise ValueError("norm_first and causal must be booleans")
        if self.embedding_scale is not None and (not math.isfinite(self.embedding_scale) or self.embedding_scale <= 0):
            raise ValueError("embedding_scale must be positive or null for sqrt(dimension)")
        if self.input_representation not in {"flat", "binding_pairs"}:
            raise ValueError("input_representation must be flat or binding_pairs")
        if self.input_representation == "binding_pairs" and self.embedding_dim % 2:
            raise ValueError("binding-pair representations need an even embedding dimension")


class BindingTransformer(nn.Module):
    def __init__(self, vocab_size: int, config: TransformerConfig, heads: dict[str, HeadConfig]):
        super().__init__()
        if not heads:
            raise ValueError("at least one prediction head is required")
        for name, head in heads.items():
            if not name or "." in name:
                raise ValueError("head names must be nonempty and contain no dots")
            if type(head.layer) is not int or not 1 <= head.layer <= config.num_layers:
                raise ValueError("head layers are one-based and must exist")
            if type(head.num_classes) is not int or head.num_classes < 1:
                raise ValueError("head num_classes must be positive")
            if head.readout not in {"cls", "mean", "last", "token"}:
                raise ValueError("head readout must be cls, mean, last, or token")
            if type(head.hidden_dim) is not int or head.hidden_dim < 0:
                raise ValueError("head hidden_dim must be nonnegative")
        self.config = config
        self.head_configs = dict(heads)
        embedding_width = config.embedding_dim // 2 if config.input_representation == "binding_pairs" else config.embedding_dim
        self.embedding = nn.Embedding(vocab_size, embedding_width, padding_idx=0)
        self.query_marker = nn.Parameter(torch.zeros(config.embedding_dim)) if config.input_representation == "binding_pairs" else None
        self.dropout = nn.Dropout(config.dropout)
        self.position_embedding = None
        if config.positional_encoding == "learned":
            self.position_embedding = nn.Embedding(config.max_length, config.embedding_dim)
        positions = torch.arange(config.max_length).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, config.embedding_dim, 2) * (-math.log(10000) / config.embedding_dim))
        encoding = torch.zeros(config.max_length, config.embedding_dim)
        encoding[:, 0::2] = torch.sin(positions * frequencies)
        encoding[:, 1::2] = torch.cos(positions * frequencies[:config.embedding_dim // 2])
        self.register_buffer("sinusoidal_positions", encoding, persistent=False)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=config.embedding_dim, nhead=config.num_heads,
                dim_feedforward=config.feedforward_dim, dropout=config.dropout,
                activation="gelu", batch_first=True, norm_first=config.norm_first,
            )
            for _ in range(config.num_layers)
        ])
        self.heads = nn.ModuleDict()
        for name, head in heads.items():
            modules = [nn.LayerNorm(config.embedding_dim)]
            if head.hidden_dim:
                modules.extend([nn.Linear(config.embedding_dim, head.hidden_dim), nn.GELU()])
            modules.append(nn.Linear(head.hidden_dim or config.embedding_dim, head.num_classes))
            self.heads[name] = nn.Sequential(*modules)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict:
        expected_dimensions = 3 if self.config.input_representation == "binding_pairs" else 2
        if input_ids.ndim != expected_dimensions or attention_mask.shape != input_ids.shape[:2]:
            raise ValueError("input_ids and attention_mask must match the configured token representation")
        if expected_dimensions == 3 and input_ids.shape[-1] != 2:
            raise ValueError("binding-pair tokens need exactly two identifier IDs")
        if attention_mask.dtype != torch.bool:
            raise ValueError("attention_mask must be boolean, with True for real tokens")
        length = input_ids.shape[1]
        if length == 0 or length > self.config.max_length:
            raise ValueError("input sequence is empty or exceeds max_length")
        # Batches use right padding and contain a CLS token in the first position.
        scale = math.sqrt(self.config.embedding_dim) if self.config.embedding_scale is None else self.config.embedding_scale
        embedded = self.embedding(input_ids)
        if self.config.input_representation == "binding_pairs":
            hidden = torch.cat((embedded[:, :, 0], embedded[:, :, 1]), dim=-1) * scale
            marker = torch.zeros_like(hidden)
            marker[:, 0] = self.query_marker
            hidden = hidden + marker
        else:
            hidden = embedded * scale
        if self.position_embedding is not None:
            hidden = hidden + self.position_embedding(torch.arange(length, device=input_ids.device))
        elif self.config.positional_encoding == "sinusoidal":
            hidden = hidden + self.sinusoidal_positions[:length]
        hidden = self.dropout(hidden)
        causal_mask = None
        if self.config.causal:
            causal_mask = torch.ones(length, length, dtype=torch.bool, device=input_ids.device).triu(1)
        representations = []
        for layer in self.layers:
            hidden = layer(hidden, src_mask=causal_mask, src_key_padding_mask=~attention_mask)
            representations.append(hidden)
        logits = {}
        for name, head in self.head_configs.items():
            representation = representations[head.layer - 1]
            if head.readout == "cls":
                representation = representation[:, 0]
            elif head.readout == "mean":
                mask = attention_mask.unsqueeze(-1)
                representation = (representation * mask).sum(1) / mask.sum(1).clamp_min(1)
            elif head.readout == "last":
                indices = attention_mask.sum(1) - 1
                representation = representation[torch.arange(len(input_ids), device=input_ids.device), indices]
            logits[name] = self.heads[name](representation)
        return {"hidden_states": tuple(representations), "logits": logits}


@dataclass(frozen=True)
class LossConfig:
    head: str
    target: str
    weight: float = 1.0
    kind: str = "cross_entropy"
    ignore_index: int = -100

    def __post_init__(self):
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("loss weight must be finite and nonnegative")
        if self.kind not in {"cross_entropy", "weighted_cross_entropy", "mse"}:
            raise ValueError("loss kind must be cross_entropy, weighted_cross_entropy, or mse")


def compute_losses(logits: dict[str, torch.Tensor], targets: dict[str, torch.Tensor], specs: list[LossConfig]):
    """Targets must be supplied explicitly by the caller for each active loss."""
    active = [spec for spec in specs if spec.weight > 0]
    if not active:
        raise ValueError("at least one loss must have positive weight")
    components = {}
    total = None
    for spec in active:
        prediction = logits[spec.head]
        target = targets[spec.target]
        if spec.kind in {"cross_entropy", "weighted_cross_entropy"}:
            if target.dtype != torch.long or prediction.shape[:-1] != target.shape:
                raise ValueError("cross-entropy targets must be int64 with the logits' non-class shape")
            flat_targets = target.reshape(-1)
            valid = flat_targets != spec.ignore_index
            example_weights = None
            if spec.kind == "weighted_cross_entropy":
                example_weights = targets[f"{spec.target}_weights"]
                if target.ndim != 1 or example_weights.shape != target.shape or not example_weights.is_floating_point():
                    raise ValueError("weighted cross-entropy requires one floating weight per classified example")
                if not torch.isfinite(example_weights).all() or (example_weights < 0).any():
                    raise ValueError("example weights must be finite and nonnegative")
            # A fully ignored auxiliary batch contributes zero and keeps a valid graph.
            if valid.any():
                if example_weights is None:
                    loss = F.cross_entropy(prediction.reshape(-1, prediction.shape[-1]), flat_targets, ignore_index=spec.ignore_index)
                else:
                    individual = F.cross_entropy(prediction, target, ignore_index=spec.ignore_index, reduction="none")
                    loss = (individual * example_weights).sum() / len(target)
            else:
                loss = prediction.sum() * 0
        else:
            if prediction.shape != target.shape or not target.is_floating_point():
                raise ValueError("MSE requires floating targets with exactly matching shapes")
            loss = F.mse_loss(prediction, target)
        key = f"{spec.head}/{spec.target}/{spec.kind}"
        if key in components:
            raise ValueError("duplicate loss specification")
        components[key] = loss
        weighted = spec.weight * loss
        total = weighted if total is None else total + weighted
    return total, components
