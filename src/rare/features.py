"""Channel excess reductions and causal envelope helpers for RARE."""

from __future__ import annotations

import numpy as np


TOP_CHANNEL_QUANTILE = 0.75


def topq_mean(excess: np.ndarray, quantile: float = TOP_CHANNEL_QUANTILE) -> np.ndarray:
    """Mean the largest ``1 - quantile`` fraction of finite channel excesses per step."""

    excess = np.asarray(excess, dtype=np.float64)
    if excess.ndim != 2:
        raise ValueError("excess must have shape [time, channels]")
    channels = excess.shape[1]
    count = max(int(round((1.0 - float(quantile)) * channels)), 1)
    output = np.full(len(excess), np.nan, dtype=np.float64)
    for index, row in enumerate(excess):
        finite = row[np.isfinite(row)]
        if finite.size:
            output[index] = float(np.mean(np.sort(finite)[-min(count, len(finite)) :]))
    return output


def _top_mean(excess: np.ndarray, count: int) -> np.ndarray:
    values = np.asarray(excess, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("excess must have shape [time, channel]")
    output = np.full(len(values), np.nan, dtype=np.float64)
    for index, row in enumerate(values):
        finite = row[np.isfinite(row)]
        if finite.size:
            keep = min(max(int(count), 1), finite.size)
            output[index] = float(np.mean(np.sort(finite)[-keep:]))
    return output.astype(np.float32)


def score_reductions(excess: np.ndarray) -> dict[str, np.ndarray]:
    """Compute the four frozen channel-excess scalar reductions."""

    values = np.asarray(excess, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("excess must have shape [time, channel]")
    channels = values.shape[1]
    return {
        "A0_Top25Mean": _top_mean(values, max(1, int(round(0.25 * channels)))),
        "A1_MaxExcess": _top_mean(values, 1),
        "A2_Top10Mean": _top_mean(values, max(1, int(round(0.10 * channels)))),
        "A3_Top3Mean": _top_mean(values, min(3, channels)),
    }


def rolling_fallback_envelope(
    y: np.ndarray,
    original_envelope: np.ndarray,
    gamma: np.ndarray,
    *,
    window: int = 512,
    minimum: int = 64,
    quantile: float = 0.99,
) -> np.ndarray:
    """Blend predicted envelope with per-channel empirical quantile of strictly prior rows."""

    values = np.asarray(y, dtype=np.float64)
    original = np.asarray(original_envelope, dtype=np.float64)
    confidence = np.asarray(gamma, dtype=np.float64)
    if values.shape != original.shape or values.shape != confidence.shape or values.ndim != 2:
        raise ValueError("y, original_envelope, and gamma must share [time, channel] shape")
    if int(window) < 1 or int(minimum) < 1 or int(minimum) > int(window):
        raise ValueError("invalid rolling history limits")
    output = original.copy()
    for time_index in range(len(values)):
        history = values[max(0, time_index - int(window)) : time_index]
        for channel in range(values.shape[1]):
            finite = history[:, channel]
            finite = finite[np.isfinite(finite)]
            weight = confidence[time_index, channel]
            if finite.size < int(minimum) or not np.isfinite(weight):
                continue
            rolling = float(np.quantile(finite, float(quantile)))
            weight = float(np.clip(weight, 0.0, 1.0))
            output[time_index, channel] = weight * original[time_index, channel] + (1.0 - weight) * rolling
    return output.astype(np.float32)
