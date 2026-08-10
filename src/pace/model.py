"""Final memory-only PACE and same-evidence quantile envelopes."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .memory import PATCH_LENGTH, QUERY_LENGTH, TOKEN_FEATURES


HIDDEN_WIDTH = 64
ATTENTION_HEADS = 4
ENCODER_LAYERS = 2
PINBALL_QUANTILE = 0.99


def _manual_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    torch.set_num_threads(2)


def _uniform_memory_value(attention: nn.MultiheadAttention, embedded_memory: torch.Tensor) -> torch.Tensor:
    if attention.in_proj_weight is None:
        raise ValueError("packed Q/K/V weights are required")
    _, _, weight_v = attention.in_proj_weight.chunk(3, dim=0)
    if attention.in_proj_bias is None:
        bias_v = None
    else:
        _, _, bias_v = attention.in_proj_bias.chunk(3, dim=0)
    projected = F.linear(embedded_memory, weight_v, bias_v).mean(dim=1)
    return F.linear(projected, attention.out_proj.weight, attention.out_proj.bias)


class PACEEnvelope(nn.Module):
    """The frozen two-logit, memory-only PACE inference graph.

    ``full`` uses the recent window only as an attention query, zeros the local
    expert, and lets the two-way null-versus-memory gate attenuate the retrieved
    memory value. The three formal variants each remove exactly one capacity.
    """

    VARIANTS = {"full", "no_gate", "no_query", "pooled_history"}

    def __init__(
        self,
        seed: int,
        variant: str = "full",
        hidden: int = HIDDEN_WIDTH,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"unknown PACE variant: {variant}")
        _manual_seed(seed)
        self.seed = int(seed)
        self.variant = variant
        hidden = int(hidden)
        self.device_name = str(device)
        patch_count = QUERY_LENGTH // PATCH_LENGTH
        self.embed_query = nn.Linear(PATCH_LENGTH, hidden)
        self.query_position = nn.Parameter(torch.zeros(1, patch_count, hidden))
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=ATTENTION_HEADS,
            dim_feedforward=2 * hidden,
            batch_first=True,
            dropout=0.0,
        )
        self.query_encoder = nn.TransformerEncoder(layer, num_layers=ENCODER_LAYERS)
        self.embed_memory = nn.Linear(TOKEN_FEATURES, hidden)
        self.cross_attention = nn.MultiheadAttention(hidden, ATTENTION_HEADS, batch_first=True)
        self.confidence_gate = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2)
        )
        self.envelope_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        if variant == "no_gate":
            for parameter in self.confidence_gate.parameters():
                parameter.requires_grad_(False)
        if variant in {"no_query", "pooled_history"}:
            self.query_position.requires_grad_(False)
            for module in (self.embed_query, self.query_encoder):
                for parameter in module.parameters():
                    parameter.requires_grad_(False)
        self.to(device)

    def forward(
        self,
        recent: torch.Tensor,
        tokens: torch.Tensor,
        return_diagnostics: bool = False,
    ):
        if recent.ndim != 2 or recent.shape[1] != QUERY_LENGTH:
            raise ValueError("recent must have shape [batch, 64]")
        if tokens.ndim != 3 or tokens.shape[0] != recent.shape[0] or tokens.shape[2] != TOKEN_FEATURES:
            raise ValueError("tokens must have shape [batch, memory_rows, 10]")
        embedded_memory = self.embed_memory(tokens)
        query_free = self.variant in {"no_query", "pooled_history"}
        if query_free:
            memory_expert = _uniform_memory_value(self.cross_attention, embedded_memory)
            attention = torch.full(
                (tokens.shape[0], tokens.shape[1]),
                1.0 / tokens.shape[1],
                dtype=tokens.dtype,
                device=tokens.device,
            )
        else:
            patches = recent.reshape(recent.shape[0], QUERY_LENGTH // PATCH_LENGTH, PATCH_LENGTH)
            encoded = self.query_encoder(self.embed_query(patches) + self.query_position)
            query = encoded.mean(dim=1)
            retrieved, weights = self.cross_attention(
                query[:, None], embedded_memory, embedded_memory, need_weights=True
            )
            memory_expert = retrieved[:, 0]
            attention = weights[:, 0]
        local_expert = torch.zeros_like(memory_expert)
        if self.variant == "no_gate":
            memory_confidence = torch.ones(
                memory_expert.shape[0], dtype=memory_expert.dtype, device=memory_expert.device
            )
        else:
            gate = torch.softmax(
                self.confidence_gate(torch.cat([local_expert, memory_expert], dim=1)), dim=1
            )
            memory_confidence = gate[:, 1]
        fused = memory_confidence[:, None] * memory_expert
        prediction = F.softplus(self.envelope_head(fused)[:, 0])
        if not return_diagnostics:
            return prediction
        return prediction, {
            "local_expert": local_expert,
            "memory_expert": memory_expert,
            "memory_confidence": memory_confidence,
            "fused": fused,
            "attention": attention,
        }


class GRUQuantileEnvelope(nn.Module):
    """Single-layer GRU-64 same-evidence conditional-quantile control."""

    def __init__(self, seed: int, device: str | torch.device = "cpu") -> None:
        super().__init__()
        _manual_seed(seed)
        self.seed = int(seed)
        self.gru = nn.GRU(1, HIDDEN_WIDTH, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(HIDDEN_WIDTH, HIDDEN_WIDTH), nn.ReLU(), nn.Linear(HIDDEN_WIDTH, 1)
        )
        self.to(device)

    def forward(self, recent: torch.Tensor, tokens: torch.Tensor | None = None) -> torch.Tensor:
        hidden, _ = self.gru(recent.unsqueeze(-1))
        return F.softplus(self.head(hidden[:, -1])[:, 0])


class LinearQuantileEnvelope(nn.Module):
    """Linear quantile-regression same-evidence control."""

    def __init__(self, seed: int, device: str | torch.device = "cpu") -> None:
        super().__init__()
        _manual_seed(seed)
        self.seed = int(seed)
        self.linear = nn.Linear(QUERY_LENGTH, 1)
        self.to(device)

    def forward(self, recent: torch.Tensor, tokens: torch.Tensor | None = None) -> torch.Tensor:
        return F.softplus(self.linear(recent)[:, 0])


def inference_parameter_count(model: nn.Module) -> int:
    """Count parameters in the instantiated inference graph."""

    return int(sum(parameter.numel() for parameter in model.parameters()))
