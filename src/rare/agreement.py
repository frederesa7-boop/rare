"""RARE 2-of-3 temporal reference agreement and complete ten-rule ablation logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .gates import FixedQuantileGate, RollingQuantileGate, replay_gate_grid


TEN_VOTE_RULES = (
    "Full",
    "H&G",
    "H&L",
    "G&L",
    "H&(G|L)",
    "H-only",
    "G-only",
    "L-only",
    "OR",
    "AND",
)


@dataclass(frozen=True)
class AgreementResult:
    """Frozen branch votes and RARE 2-of-3 agreement actions over an alpha grid."""

    fire: np.ndarray
    quorum_feasible: np.ndarray
    historical_fire: np.ndarray
    global_fire: np.ndarray
    local_fire: np.ndarray
    historical_threshold: np.ndarray
    global_threshold: np.ndarray
    local_threshold: np.ndarray


def native_scalar_score(evidence: np.ndarray) -> np.ndarray:
    """Compute the top-1 channel evidence score ``max_c y_{t,c}`` per step."""

    values = np.asarray(evidence, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("ranker evidence must have shape [time, channel]")
    finite = np.isfinite(values)
    safe = np.where(finite, values, -np.inf)
    score = np.max(safe, axis=1)
    score[~finite.any(axis=1)] = np.nan
    return score


def trimmed_calibration(
    score: np.ndarray,
    start: int,
    stop: int,
    min_size: int = 8,
) -> np.ndarray:
    """Apply the finite and ``median + 8 * IQR`` calibration self-cleaning rule."""

    values = np.asarray(score, dtype=np.float64).reshape(-1)
    if not 0 <= int(start) < int(stop) <= len(values):
        raise ValueError("invalid calibration slice")
    calibration = values[int(start) : int(stop)]
    calibration = calibration[np.isfinite(calibration)]
    if len(calibration) < int(min_size):
        return np.empty(0, dtype=np.float64)
    median = float(np.median(calibration))
    q75, q25 = np.percentile(calibration, [75, 25])
    bound = median + 8.0 * max(float(q75 - q25), 1e-9)
    trimmed = calibration[calibration <= bound]
    if len(trimmed) < int(min_size):
        return np.empty(0, dtype=np.float64)
    return trimmed


def combine_branch_votes(
    h_fire: np.ndarray,
    g_fire: np.ndarray,
    l_fire: np.ndarray,
    rule: str = "Full",
) -> np.ndarray:
    """Evaluate any of the ten Boolean combinations of (H, G, L) branch votes."""

    h = np.asarray(h_fire, dtype=bool)
    g = np.asarray(g_fire, dtype=bool)
    l = np.asarray(l_fire, dtype=bool)
    if not (h.shape == g.shape == l.shape):
        raise ValueError("H, G, and L vote arrays must share the same shape")
    if rule == "Full":
        return (h.astype(np.int8) + g.astype(np.int8) + l.astype(np.int8)) >= 2
    if rule == "H&G":
        return h & g
    if rule == "H&L":
        return h & l
    if rule == "G&L":
        return g & l
    if rule == "H&(G|L)":
        return h & (g | l)
    if rule == "H-only":
        return h.copy()
    if rule == "G-only":
        return g.copy()
    if rule == "L-only":
        return l.copy()
    if rule == "OR":
        return h | g | l
    if rule == "AND":
        return h & g & l
    raise ValueError(f"unknown vote rule: {rule!r}; expected one of {TEN_VOTE_RULES}")


def replay_ten_rules(
    h_fire: np.ndarray,
    g_fire: np.ndarray,
    l_fire: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return frozen Fire/Hold grids for all ten Boolean vote rules."""

    return {rule: combine_branch_votes(h_fire, g_fire, l_fire, rule) for rule in TEN_VOTE_RULES}


def rare_agreement_actions(
    historical_score: np.ndarray,
    native_score: np.ndarray,
    *,
    a: int,
    b: int,
    alphas: Iterable[float],
    local_window: int = 512,
    reset_points: Iterable[int] = (),
) -> AgreementResult:
    """Compute strictly past-only RARE (2-of-3) exposure actions over ``[b, T)``.

    Calibration uses ``[a, b)`` with the common ``median + 8 * IQR`` trimming rule.
    Each branch votes independently at the common nominal level ``alpha``:
    - ``H`` (Historical Context): ``FixedQuantileGate`` on ``historical_score``
    - ``G`` (Global Anchor): ``FixedQuantileGate`` on ``native_score``
    - ``L`` (Local Adaptive): ``RollingQuantileGate(window=512)`` on ``native_score``
    RARE fires iff at least two branches vote Fire (failing closed when fewer than
    two branches have finite calibration thresholds).
    """

    h_vals = np.asarray(historical_score, dtype=np.float64).reshape(-1)
    n_vals = np.asarray(native_score, dtype=np.float64).reshape(-1)
    if h_vals.shape != n_vals.shape:
        raise ValueError("historical_score and native_score must have identical length")
    alpha_arr = np.asarray(list(alphas), dtype=np.float64)

    h_cal = trimmed_calibration(h_vals, a, b)
    n_cal = trimmed_calibration(n_vals, a, b)

    h_trace = replay_gate_grid(FixedQuantileGate, h_cal, alpha_arr, h_vals[int(b) :], reset_points=reset_points)
    g_trace = replay_gate_grid(FixedQuantileGate, n_cal, alpha_arr, n_vals[int(b) :], reset_points=reset_points)
    l_trace = replay_gate_grid(
        RollingQuantileGate,
        n_cal,
        alpha_arr,
        n_vals[int(b) :],
        reset_points=reset_points,
        window=int(local_window),
    )

    fire = combine_branch_votes(h_trace.fire, g_trace.fire, l_trace.fire, rule="Full")
    feasible = (
        np.isfinite(h_trace.threshold).astype(np.int8)
        + np.isfinite(g_trace.threshold).astype(np.int8)
        + np.isfinite(l_trace.threshold).astype(np.int8)
    ) >= 2
    if np.any(fire & ~feasible):
        raise RuntimeError("RARE fired without two finite branch thresholds")

    return AgreementResult(
        fire=fire,
        quorum_feasible=feasible,
        historical_fire=h_trace.fire,
        global_fire=g_trace.fire,
        local_fire=l_trace.fire,
        historical_threshold=h_trace.threshold,
        global_threshold=g_trace.threshold,
        local_threshold=l_trace.threshold,
    )
