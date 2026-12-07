"""Causal multiscale memory bank for the RARE Historical Context encoder.

All anchor statistics and memory tokens at time index ``t`` are computed
strictly from past observations ``y[:t]``.
"""

from __future__ import annotations

import numpy as np


QUERY_LENGTH = 64
PATCH_LENGTH = 8
ANCHOR_WINDOW = 1024
MEMORY_HORIZON = 16384
TOKEN_FEATURES = 10
REFRESH_STRIDE = 64

# Row 0 is the history-free compatibility slot; rows 1..7 are the seven
# geometric causal history scales spanning lags [64, 16384].
PAPER_MEMORY_PAIRS = (
    (64, 64),
    (64, 128),
    (128, 256),
    (256, 512),
    (512, 1024),
    (1024, 2048),
    (2048, 4096),
    (4096, 16384),
)
STRICT_HISTORY_PAIRS = PAPER_MEMORY_PAIRS[1:]
POOLED_HISTORY_PAIR = (64, 16384)


def segment_token(segment: np.ndarray, age: float, duration: float) -> np.ndarray:
    """Return the ten frozen causal summary statistics for one history range."""

    segment = np.asarray(segment, dtype=np.float64)
    if segment.ndim != 2:
        raise ValueError("segment must have shape [time, channels]")
    channels = segment.shape[1]
    if len(segment) < 4:
        output = np.zeros((channels, TOKEN_FEATURES), dtype=np.float32)
        output[:, 8] = np.log1p(age)
        output[:, 9] = np.log1p(max(duration, 1))
        return output
    finite = np.isfinite(segment)
    values = np.where(finite, segment, np.nan)
    median = np.nanmedian(values, axis=0)
    q75 = np.nanquantile(values, 0.75, axis=0)
    q25 = np.nanquantile(values, 0.25, axis=0)
    q01 = np.nanquantile(values, 0.01, axis=0)
    q99 = np.nanquantile(values, 0.99, axis=0)
    length = len(segment)
    x = np.arange(length) - (length - 1) / 2.0
    centered = np.nan_to_num(values - np.nanmean(values, axis=0))
    slope = (x[:, None] * centered).sum(axis=0) / max(float((x * x).sum()), 1e-9)
    delta = np.nan_to_num(values[-1] - values[0])
    volatility = np.nanstd(np.diff(values, axis=0), axis=0)
    valid_fraction = finite.mean(axis=0)
    token = np.stack(
        [
            median,
            q75 - q25,
            q01,
            q99,
            slope * length,
            delta,
            volatility,
            valid_fraction,
            np.full(channels, np.log1p(age)),
            np.full(channels, np.log1p(max(duration, 1))),
        ],
        axis=1,
    )
    return np.nan_to_num(token, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_anchor(y: np.ndarray, time_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Build the causal per-channel median/IQR anchor from trailing 1,024 rows."""

    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError("y must have shape [time, channels]")
    time_index = int(time_index)
    if not 0 <= time_index <= len(y):
        raise ValueError("time_index is outside y")
    segment = y[max(time_index - ANCHOR_WINDOW, 0) : time_index]
    if len(segment) == 0:
        raise ValueError("anchor requires at least one past row")
    values = np.where(np.isfinite(segment), segment, np.nan)
    median = np.nanmedian(values, axis=0)
    q75 = np.nanquantile(values, 0.75, axis=0)
    q25 = np.nanquantile(values, 0.25, axis=0)
    scale = np.maximum(q75 - q25, 1e-3)
    return (
        np.nan_to_num(median).astype(np.float32),
        np.nan_to_num(scale, nan=1.0).astype(np.float32),
    )


def _pairs_for_layout(layout: str) -> tuple[tuple[int, int], ...]:
    if layout == "paper":
        return PAPER_MEMORY_PAIRS
    if layout == "strict7":
        return STRICT_HISTORY_PAIRS
    if layout == "pooled_history":
        return (POOLED_HISTORY_PAIR,)
    raise ValueError(f"unknown memory layout: {layout}")


def build_memory_tokens(y: np.ndarray, time_index: int, layout: str = "paper") -> np.ndarray:
    """Build causal memory tokens with shape ``[tokens, channels, 10]``."""

    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError("y must have shape [time, channels]")
    time_index = int(time_index)
    if not 0 <= time_index <= len(y):
        raise ValueError("time_index is outside y")
    tokens = []
    for low, high in _pairs_for_layout(layout):
        start = max(time_index - high, 0)
        stop = time_index - low
        if stop <= start + 2:
            segment = np.empty((0, y.shape[1]), dtype=np.float64)
            duration = 0
        else:
            segment = y[start:stop]
            duration = stop - start
        tokens.append(segment_token(segment, (low + high) / 2.0, duration))
    return np.stack(tokens, axis=0)


def standardize_recent_and_tokens(
    recent: np.ndarray,
    tokens: np.ndarray,
    median: np.ndarray,
    scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the frozen equivariant per-channel coordinate transform."""

    standardized_recent = (recent - median[:, None]) / scale[:, None]
    standardized_tokens = np.asarray(tokens, dtype=np.float64).copy()
    for column in (0, 2, 3):
        standardized_tokens[:, :, column] = (
            standardized_tokens[:, :, column] - median[None, :]
        ) / scale[None, :]
    for column in (1, 4, 5, 6):
        standardized_tokens[:, :, column] /= scale[None, :]
    return (
        np.nan_to_num(standardized_recent, nan=0.0).astype(np.float32),
        np.nan_to_num(standardized_tokens, nan=0.0).astype(np.float32),
    )
