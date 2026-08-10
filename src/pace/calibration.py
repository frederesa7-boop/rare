"""Finite-sample conformal calibration for frozen PACE scores."""

from __future__ import annotations

import numpy as np


def conformal_threshold(calibration: np.ndarray, alpha: float) -> float:
    """Return the split-conformal upper threshold with finite-sample correction."""

    values = np.asarray(calibration, dtype=np.float64)
    values = np.sort(values[np.isfinite(values)])
    if values.size == 0:
        raise ValueError("calibration contains no finite values")
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    index = int(np.ceil((values.size + 1) * (1.0 - float(alpha))) - 1)
    return float(values[np.clip(index, 0, values.size - 1)])


def calibrated_fire(score: np.ndarray, calibration: np.ndarray, alpha: float) -> np.ndarray:
    """Apply a frozen conformal threshold; non-finite scores never fire."""

    score = np.asarray(score, dtype=np.float64)
    threshold = conformal_threshold(calibration, alpha)
    return np.isfinite(score) & (score > threshold)
