# -*- coding: utf-8 -*-
"""Pure helpers for subtractive ablations of the final memory-only PACE core.

This module contains no training entry point.  It defines the strict seven-row
history layout, the one-token full-horizon collapse, the uniform-attention
value path, and the fixed fit-normal anchor used by later matched retrains.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


HERE = Path(__file__).resolve().parent
REMOTE = HERE / "remote_4090"
if str(REMOTE) not in sys.path:
    sys.path.insert(0, str(REMOTE))

from a3e_envelope import (  # noqa: E402
    A3EModel,
    RECENT,
    SEG_PAIRS,
    STRIDE,
    TOKEN_F,
    _standardize,
    build_anchor,
    build_tokens,
    seg_token,
)


STRICT_HISTORY_PAIRS = tuple((int(lo), int(hi)) for lo, hi in SEG_PAIRS if lo < hi)
POOLED_HISTORY_PAIR = (STRICT_HISTORY_PAIRS[0][0], STRICT_HISTORY_PAIRS[-1][1])
PREDICTION_CHUNK = 2048


def history_segment_pairs() -> tuple[tuple[int, int], ...]:
    """Return the seven nonempty causal memory ranges."""
    return STRICT_HISTORY_PAIRS


def _token_for_pair(y: np.ndarray, t: int, pair: tuple[int, int]) -> np.ndarray:
    lo, hi = pair
    start = max(int(t) - hi, 0)
    stop = int(t) - lo
    if stop <= start + 2:
        segment = np.empty((0, y.shape[1]), dtype=np.float64)
        duration = 0
    else:
        segment = y[start:stop]
        duration = stop - start
    return seg_token(segment, (lo + hi) / 2.0, duration)


def build_subtractive_tokens(y: np.ndarray, t: int, layout: str) -> np.ndarray:
    """Build either seven strict history tokens or one full-horizon token."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError("y must have shape [time, channels]")
    if layout == "incumbent8":
        return build_tokens(y, int(t))
    if layout == "strict7":
        pairs = STRICT_HISTORY_PAIRS
    elif layout == "pooled_history":
        pairs = (POOLED_HISTORY_PAIR,)
    else:
        raise ValueError(f"unknown subtractive token layout: {layout}")
    tokens = [_token_for_pair(y, int(t), pair) for pair in pairs]
    out = np.stack(tokens, axis=0)
    if out.shape[2] != TOKEN_F:
        raise AssertionError(f"unexpected token feature count: {out.shape}")
    return out


def uniform_memory_value(attention, embedded_memory):
    """Apply the existing MHA value/output projections with uniform weights.

    Query and key projections are deliberately unused; this removes
    recent-conditioned selection without adding a replacement module.
    """
    from torch.nn import functional

    if attention.in_proj_weight is None:
        raise ValueError("uniform path requires packed Q/K/V projection weights")
    _, _, weight_v = attention.in_proj_weight.chunk(3, dim=0)
    if attention.in_proj_bias is None:
        bias_v = None
    else:
        _, _, bias_v = attention.in_proj_bias.chunk(3, dim=0)
    projected = functional.linear(embedded_memory, weight_v, bias_v).mean(dim=1)
    return functional.linear(
        projected, attention.out_proj.weight, attention.out_proj.bias
    )


class SubtractiveA3EModel(A3EModel):
    """Memory-only A3-E with one explicitly subtractive core variant."""

    VARIANTS = {
        "strict7",
        "no_gate",
        "no_query",
        "pooled_history",
        "fixed_anchor",
    }

    def __init__(
        self,
        hidden: int,
        seed: int,
        lr: float,
        core_variant: str,
        model_variant: str = "a3e",
    ) -> None:
        if core_variant not in self.VARIANTS:
            raise ValueError(f"unknown subtractive core variant: {core_variant}")
        super().__init__(hidden, seed, lr, model_variant, mode="dual2")
        self.core_variant = core_variant

        # Inactive components remain load-compatible but are excluded from the
        # optimizer, so a subtractive row cannot learn through a dead branch.
        if core_variant == "no_gate":
            for parameter in self.gate.parameters():
                parameter.requires_grad_(False)
        if core_variant in {"no_query", "pooled_history"}:
            self.pos_l.requires_grad_(False)
            for module in (self.embed_l, self.enc_l):
                for parameter in module.parameters():
                    parameter.requires_grad_(False)
        parameters = [self.pos_l] + [
            parameter
            for module in (
                self.embed_l,
                self.enc_l,
                self.embed_m,
                self.xattn,
                self.gate,
                self.head,
                self.head_l,
                self.head_m,
                self.head_hz,
            )
            for parameter in module.parameters()
        ]
        self.opt = self.torch.optim.Adam(
            [parameter for parameter in parameters if parameter.requires_grad],
            lr=float(lr),
        )

    def _experts(self, rz, tok, drop_local=None, drop_mem=None, drop_expert=None):
        """Return a memory-only state under the selected subtraction."""
        torch = self.torch
        batch = tok.shape[0]
        embedded_memory = self.embed_m(tok)
        if drop_mem is not None:
            embedded_memory = embedded_memory * drop_mem[:, None, None]

        query_free = self.core_variant in {"no_query", "pooled_history"}
        if query_free:
            hidden_local = torch.zeros(
                batch, embedded_memory.shape[-1], device=tok.device, dtype=tok.dtype
            )
            hidden_memory = uniform_memory_value(self.xattn, embedded_memory)
            attention_weights = torch.full(
                (batch, 1, embedded_memory.shape[1]),
                1.0 / embedded_memory.shape[1],
                device=tok.device,
                dtype=tok.dtype,
            )
        else:
            patches = rz.reshape(batch, -1, self.embed_l.in_features)
            encoded = self.enc_l(self.embed_l(patches) + self.pos_l)
            query = encoded.mean(dim=1)
            retrieved, attention_weights = self.xattn(
                query[:, None], embedded_memory, embedded_memory, need_weights=True
            )
            hidden_memory = retrieved[:, 0]
            hidden_local = torch.zeros_like(query)

        if self.core_variant == "no_gate":
            fused = hidden_memory
            gate = torch.zeros(batch, 3, device=tok.device, dtype=tok.dtype)
            gate[:, 1] = 1.0
        else:
            two_way = torch.softmax(
                self.gate(torch.cat([hidden_local, hidden_memory], dim=1)), dim=1
            )
            fused = two_way[:, 1:2] * hidden_memory
            gate = torch.cat(
                [two_way, torch.zeros(batch, 1, device=tok.device, dtype=tok.dtype)],
                dim=1,
            )
        return fused, hidden_local, hidden_memory, gate, attention_weights


def fixed_fit_anchor(
    y: np.ndarray,
    fit_rows: np.ndarray,
    fit_end: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate one median/IQR anchor from eligible fit-normal rows only."""
    y = np.asarray(y, dtype=np.float64)
    fit_rows = np.asarray(fit_rows, dtype=bool)
    if y.ndim != 2 or fit_rows.shape != (len(y),):
        raise ValueError("y/fit_rows shape mismatch")
    eligible = fit_rows & (np.arange(len(y)) < int(fit_end))
    segment = np.where(np.isfinite(y[eligible]), y[eligible], np.nan)
    if segment.size == 0:
        raise ValueError("fixed anchor has no eligible fit-normal rows")
    median = np.nanmedian(segment, axis=0)
    q75 = np.nanquantile(segment, 0.75, axis=0)
    q25 = np.nanquantile(segment, 0.25, axis=0)
    scale = np.maximum(q75 - q25, 1e-3)
    return (
        np.nan_to_num(median).astype(np.float32),
        np.nan_to_num(scale, nan=1.0).astype(np.float32),
    )


def _layout_for_variant(core_variant: str) -> str:
    if core_variant not in SubtractiveA3EModel.VARIANTS:
        raise ValueError(f"unknown subtractive core variant: {core_variant}")
    if core_variant == "pooled_history":
        return "pooled_history"
    if core_variant == "strict7":
        return "strict7"
    return "incumbent8"


def build_subtractive_samples(
    y: np.ndarray,
    times: np.ndarray,
    horizon_limit: int,
    core_variant: str,
    fixed_anchor: tuple[np.ndarray, np.ndarray] | None = None,
):
    """Build the unchanged pinball-training arrays for one subtraction."""
    y = np.asarray(y, dtype=np.float64)
    times = np.asarray(times, dtype=int)
    layout = _layout_for_variant(core_variant)
    if core_variant == "fixed_anchor" and fixed_anchor is None:
        raise ValueError("fixed_anchor variant requires a fit-normal anchor")
    windows = sliding_window_view(y, RECENT, axis=0)
    cache: dict[int, tuple[tuple[np.ndarray, np.ndarray], np.ndarray]] = {}
    recent_rows, token_rows, targets, target4, target16 = [], [], [], [], []
    for time_index in times:
        anchor_point = (int(time_index) // 16) * 16
        if anchor_point not in cache:
            anchor = fixed_anchor or build_anchor(y, anchor_point)
            tokens = build_subtractive_tokens(y, anchor_point, layout)
            cache[anchor_point] = (anchor, tokens)
        (median, scale), tokens = cache[anchor_point]
        recent, standardized_tokens = _standardize(
            windows[int(time_index) - RECENT].copy(), tokens, median, scale
        )
        target = (y[int(time_index)] - median) / scale
        t4 = (
            (y[int(time_index) + 3] - median) / scale
            if int(time_index) + 3 < int(horizon_limit)
            else np.full(y.shape[1], np.nan)
        )
        t16 = (
            (y[int(time_index) + 15] - median) / scale
            if int(time_index) + 15 < int(horizon_limit)
            else np.full(y.shape[1], np.nan)
        )
        keep = np.isfinite(target)
        if not keep.any():
            continue
        recent_rows.append(recent[keep])
        token_rows.append(standardized_tokens[:, keep].transpose(1, 0, 2))
        targets.append(target[keep])
        target4.append(np.where(keep, t4, np.nan)[keep])
        target16.append(np.where(keep, t16, np.nan)[keep])
    if not recent_rows:
        return None
    return (
        np.concatenate(recent_rows).astype(np.float32),
        np.concatenate(token_rows).astype(np.float32),
        np.concatenate(targets).astype(np.float32),
        np.concatenate(target4).astype(np.float32),
        np.concatenate(target16).astype(np.float32),
    )


def predict_subtractive(
    model,
    y: np.ndarray,
    total: int,
    core_variant: str,
    fixed_anchor: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Predict a causal envelope with the selected subtractive data path."""
    y = np.asarray(y, dtype=np.float64)
    layout = _layout_for_variant(core_variant)
    if core_variant == "fixed_anchor" and fixed_anchor is None:
        raise ValueError("fixed_anchor variant requires a fit-normal anchor")
    channels = y.shape[1]
    windows = sliding_window_view(y, RECENT, axis=0)
    prediction = np.full((int(total), channels), np.nan, dtype=np.float64)
    cache: dict[int, tuple[tuple[np.ndarray, np.ndarray], np.ndarray]] = {}
    for chunk_start in range(RECENT, int(total), PREDICTION_CHUNK):
        chunk_stop = min(chunk_start + PREDICTION_CHUNK, int(total))
        recent_rows, token_rows, anchors, positions = [], [], [], []
        for time_index in range(chunk_start, chunk_stop):
            anchor_point = max((time_index // STRIDE) * STRIDE, RECENT)
            if anchor_point not in cache:
                anchor = fixed_anchor or build_anchor(y, anchor_point)
                tokens = build_subtractive_tokens(y, anchor_point, layout)
                cache[anchor_point] = (anchor, tokens)
            (median, scale), tokens = cache[anchor_point]
            recent, standardized_tokens = _standardize(
                windows[time_index - RECENT].copy(), tokens, median, scale
            )
            recent_rows.append(recent)
            token_rows.append(standardized_tokens.transpose(1, 0, 2))
            anchors.append((median, scale))
            positions.append(time_index)
        recent_array = np.concatenate(recent_rows).astype(np.float32)
        token_array = np.concatenate(token_rows).astype(np.float32)
        standardized = model.predict_u(recent_array, token_array)
        standardized = np.asarray(standardized).reshape(len(positions), channels)
        for row, time_index in enumerate(positions):
            median, scale = anchors[row]
            prediction[time_index] = median + scale * standardized[row]
    return prediction
