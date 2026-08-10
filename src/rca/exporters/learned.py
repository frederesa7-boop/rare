"""Causal adapters for the six learned SWaT evidence-export styles."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..evidence_schema import EvidenceStream


EXPORTER_STYLES = (
    "aerca",
    "crgsta",
    "fedformer",
    "gvar",
    "causalrca",
    "itransformer",
)
DISPLAY_NAMES = {
    "aerca": "AERCA-style",
    "crgsta": "CrGSTA",
    "fedformer": "FEDformer-style",
    "gvar": "GVAR-style",
    "causalrca": "CausalRCA-style",
    "itransformer": "iTransformer-style",
}
SIGNED_NEGATIVE_STYLES = {"aerca", "crgsta", "gvar", "causalrca"}


def _calibrate(residual: np.ndarray, warmup: int, fit_end: int) -> tuple[np.ndarray, np.ndarray]:
    fit = residual[int(warmup) : int(fit_end)]
    values = np.where(np.isfinite(fit), fit, np.nan)
    center = np.nanmean(values, axis=0)
    scale = np.maximum(np.nanstd(values, axis=0), 1e-6)
    return center, scale


def evidence_from_predictions(
    telemetry: np.ndarray,
    predictions: np.ndarray,
    *,
    style: str,
    warmup: int,
    fit_end: int,
) -> np.ndarray:
    """Convert one-step predictions into the style-specific frozen evidence."""

    telemetry = np.asarray(telemetry, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    if telemetry.shape != predictions.shape or telemetry.ndim != 2:
        raise ValueError("telemetry and predictions must share [time, variables] shape")
    if style not in EXPORTER_STYLES:
        raise ValueError(f"unknown learned exporter style: {style}")
    residual = predictions - telemetry
    center, scale = _calibrate(residual, warmup, fit_end)
    standardized = (residual - center) / scale
    evidence = -standardized if style in SIGNED_NEGATIVE_STYLES else np.abs(standardized)
    evidence[: int(warmup)] = np.nan
    return evidence


def export_learned_evidence(
    telemetry: np.ndarray,
    timestamps: np.ndarray,
    predictor: Callable[[np.ndarray], np.ndarray],
    *,
    style: str,
    stream_id: str,
    family: str,
    fit_end: int,
    calibration_end: int,
    warmup: int,
    case_id: str = "",
    variable_names: tuple[str, ...] | None = None,
) -> EvidenceStream:
    """Run a predictor using only ``telemetry[:t]`` for target time ``t``."""

    telemetry = np.asarray(telemetry, dtype=np.float64)
    if telemetry.ndim != 2:
        raise ValueError("telemetry must have shape [time, variables]")
    if style not in EXPORTER_STYLES:
        raise ValueError(f"unknown learned exporter style: {style}")
    if not 1 <= int(warmup) < int(fit_end):
        raise ValueError("warmup must precede fit_end")
    predictions = np.full_like(telemetry, np.nan, dtype=np.float64)
    for time_index in range(int(warmup), len(telemetry)):
        history = telemetry[:time_index].copy()
        prediction = np.asarray(predictor(history), dtype=np.float64)
        if prediction.shape != (telemetry.shape[1],):
            raise ValueError("predictor must return one value per variable")
        predictions[time_index] = prediction
    evidence = evidence_from_predictions(
        telemetry,
        predictions,
        style=style,
        warmup=warmup,
        fit_end=fit_end,
    )
    names = variable_names or tuple(f"v{index}" for index in range(telemetry.shape[1]))
    return EvidenceStream(
        stream_id=stream_id,
        family=family,
        case_id=case_id,
        timestamps=np.asarray(timestamps),
        evidence=evidence,
        variable_names=tuple(names),
        fit_end=int(fit_end),
        calibration_end=int(calibration_end),
        metadata={
            "schema_version": "pace-rca-evidence-v1",
            "exporter_style": style,
            "exporter_display_name": DISPLAY_NAMES[style],
            "strictly_causal": True,
            "prediction_input": "telemetry[:t]",
            "labels_joined": False,
        },
    )
