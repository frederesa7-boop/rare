"""Portable CrGSTA residual alignment and native ranking export contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


def align_one_step_residuals(residuals: np.ndarray, total: int, warmup: int) -> np.ndarray:
    """Align ``residuals[j]`` for prediction target ``j + warmup``."""

    residuals = np.asarray(residuals, dtype=np.float64)
    if residuals.ndim != 2 or int(warmup) < 1 or int(total) < int(warmup):
        raise ValueError("invalid residual alignment arguments")
    if len(residuals) > int(total) - int(warmup):
        raise ValueError("too many residual rows for requested total")
    aligned = np.full((int(total), residuals.shape[1]), np.nan, dtype=np.float64)
    aligned[int(warmup) : int(warmup) + len(residuals)] = residuals
    return aligned


def native_crgsta_scores(aligned_residuals: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply the frozen native score ``-(us - mean) / std``."""

    residuals = np.asarray(aligned_residuals, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)
    if residuals.ndim != 2 or mean.shape != (residuals.shape[1],) or std.shape != mean.shape:
        raise ValueError("CrGSTA calibration shape mismatch")
    return -(residuals - mean) / np.maximum(std, 1e-6)


@dataclass(frozen=True)
class CrGSTAExportConfig:
    window: int
    variables: int
    checkpoint_id: str
    residual_definition: str = "prediction_minus_current"
    strictly_causal: bool = True


class CrGSTAEncodingExporter:
    """Adapter for the audited ``encoding(X)[0]`` checkpoint interface.

    The supplied function is the first-party/internal checkpoint runner. It must
    return one-step residuals where row ``j`` predicts target ``j + window``.
    """

    def __init__(
        self,
        encoding: Callable[[np.ndarray], np.ndarray],
        config: CrGSTAExportConfig,
        calibration_mean: np.ndarray,
        calibration_std: np.ndarray,
    ) -> None:
        self.encoding = encoding
        self.config = config
        self.calibration_mean = np.asarray(calibration_mean, dtype=np.float64)
        self.calibration_std = np.asarray(calibration_std, dtype=np.float64)

    def export(self, telemetry: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        telemetry = np.asarray(telemetry, dtype=np.float32)
        residuals = np.asarray(self.encoding(telemetry), dtype=np.float64)
        aligned = align_one_step_residuals(residuals, len(telemetry), self.config.window)
        return aligned, native_crgsta_scores(
            aligned, self.calibration_mean, self.calibration_std
        )
