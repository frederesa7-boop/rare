"""Feature and score reductions shared by PACE and same-evidence controls."""

from __future__ import annotations

import numpy as np


TOP_CHANNEL_QUANTILE = 0.75


def topq_mean(excess: np.ndarray, quantile: float = TOP_CHANNEL_QUANTILE) -> np.ndarray:
    """Mean the largest 25% of finite channel excesses at each time step."""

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
