"""Recalibrate archived confirmation scores without reusing validation rows.

Round 17 exported continuous raw/head scores and a morphology score panel in
addition to its original full-normal-reference Boolean flags.  RQ4 reserves a
suffix of that reference for operating-level validation, so its confirmation
option must rebuild the flags from the earlier fit-calibration prefix only.
This module performs that deterministic, label-free reconstruction.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _length(stream: dict[str, Any]) -> int:
    for key in ("ratio_score", "raw_score", "head_score", "morph_panel"):
        if key in stream:
            arr = np.asarray(stream[key])
            if arr.ndim >= 1:
                return int(arr.shape[0])
    raise ValueError("confirmation stream has no time-indexed array")


def _scalar_flags(score: Any, T: int, lo: int, hi: int, q: float,
                  min_cal: int) -> tuple[np.ndarray, float]:
    flags = np.zeros(T, dtype=bool)
    if score is None:
        return flags, float("nan")
    values = np.asarray(score, dtype=np.float64)
    if values.ndim != 1 or len(values) != T:
        return flags, float("nan")
    cal = values[lo:hi]
    cal = cal[np.isfinite(cal)]
    if len(cal) < min_cal:
        return flags, float("nan")
    tau = float(np.quantile(cal, q))
    flags = np.isfinite(values) & (values > tau)
    return flags, tau


def _morph_flags(panel: Any, T: int, lo: int, hi: int, q: float,
                 min_cal: int, floor: float = 1.0
                 ) -> tuple[np.ndarray, np.ndarray]:
    if panel is None:
        return np.zeros(T, dtype=bool), np.empty((0, 0), dtype=np.float64)
    arr = np.asarray(panel, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, None, :]
    if arr.ndim != 3 or arr.shape[0] != T:
        return np.zeros(T, dtype=bool), np.empty((0, 0), dtype=np.float64)
    _, n_streams, n_heads = arr.shape
    thresholds = np.full((n_streams, n_heads), np.nan, dtype=np.float64)
    flags = np.zeros(arr.shape, dtype=bool)
    for stream_idx in range(n_streams):
        for head_idx in range(n_heads):
            values = arr[:, stream_idx, head_idx]
            cal = values[lo:hi]
            cal = cal[np.isfinite(cal)]
            if len(cal) < min_cal:
                continue
            tau = max(float(np.quantile(cal, q)), float(floor))
            thresholds[stream_idx, head_idx] = tau
            flags[:, stream_idx, head_idx] = np.isfinite(values) & (values > tau)
    return np.any(flags, axis=(1, 2)), thresholds


def relock_confirmation(stream: dict[str, Any], lo: int, hi: int) -> dict[str, Any]:
    """Return raw/head/morph flags calibrated only on ``[lo:hi)``.

    Parameters default to the frozen Round-15/17 confirmation settings when
    the timeline metadata does not carry an explicit value.  Event masks,
    normal-test masks, and root labels are neither accepted nor inspected.
    """
    T = _length(stream)
    lo, hi = int(lo), int(hi)
    if not (0 <= lo < hi <= T):
        raise ValueError(f"invalid confirmation calibration interval [{lo}:{hi}) for T={T}")
    meta = stream.get("meta", {}) if isinstance(stream.get("meta", {}), dict) else {}
    gate_kw = meta.get("gate_kw", {}) if isinstance(meta.get("gate_kw", {}), dict) else {}
    min_cal = int(gate_kw.get("min_cal", 8))
    q_raw = float(gate_kw.get("q_raw", 0.99))
    q_head = float(gate_kw.get("q_head", 0.99))
    q_morph = float(gate_kw.get("q_morph", 0.99))

    raw, tau_raw = _scalar_flags(stream.get("raw_score"), T, lo, hi,
                                 q_raw, min_cal)
    head, tau_head = _scalar_flags(stream.get("head_score"), T, lo, hi,
                                   q_head, min_cal)
    morph, tau_morph = _morph_flags(stream.get("morph_panel"), T, lo, hi,
                                    q_morph, min_cal)
    return {
        "raw_confirm": raw,
        "head_confirm": head,
        "morph_confirm": morph,
        "confirm": raw | head | morph,
        "raw_threshold": tau_raw,
        "head_threshold": tau_head,
        "morph_thresholds": tau_morph,
        "calibration": [lo, hi],
        "parameters": {
            "q_raw": q_raw,
            "q_head": q_head,
            "q_morph": q_morph,
            "morph_floor": 1.0,
            "min_cal": min_cal,
        },
    }


__all__ = ["relock_confirmation"]
