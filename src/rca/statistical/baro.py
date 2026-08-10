"""BARO-style robust scoring kernel evaluated strictly one step at a time.

This is the median/IQR kernel used by the audited adapters. It is not the
published BARO anomaly-window aggregation workflow.
"""

from __future__ import annotations

import numpy as np


class BAROKernel:
    name = "baro-per-step-kernel"

    def __init__(self) -> None:
        self.center: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, normal_reference: np.ndarray) -> "BAROKernel":
        reference = np.asarray(normal_reference, dtype=np.float64)
        if reference.ndim != 2 or len(reference) < 2:
            raise ValueError("normal reference must have shape [time, variables]")
        values = np.where(np.isfinite(reference), reference, np.nan)
        self.center = np.nanmedian(values, axis=0)
        self.scale = np.maximum(
            np.nanquantile(values, 0.75, axis=0) - np.nanquantile(values, 0.25, axis=0),
            1e-6,
        )
        return self

    def score_step(self, current: np.ndarray) -> np.ndarray:
        if self.center is None or self.scale is None:
            raise RuntimeError("fit must be called before scoring")
        current = np.asarray(current, dtype=np.float64)
        if current.shape != self.center.shape:
            raise ValueError("current row shape mismatch")
        return (current - self.center) / self.scale

    def transform(self, stream: np.ndarray) -> np.ndarray:
        stream = np.asarray(stream, dtype=np.float64)
        return np.stack([self.score_step(row) for row in stream], axis=0)
