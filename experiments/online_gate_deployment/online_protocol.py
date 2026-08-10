"""Label-free continuous online gate deployment utilities.

This module intentionally contains no PMAB logic. A gate fires only when its
current score exceeds a threshold calibrated from a disjoint normal calibration
slice.
"""

from __future__ import annotations

from math import ceil
from typing import Iterable

import numpy as np


def finite_values(x: np.ndarray) -> np.ndarray:
    """Return finite values as a flat float array."""
    arr = np.asarray(x, dtype=float).reshape(-1)
    return arr[np.isfinite(arr)]


def conformal_threshold(cal_scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal upper-tail threshold.

    Uses the 1-based k-th order statistic with
    k = ceil((n + 1) * (1 - alpha)). If k exceeds n, the requested alpha is too
    small for the calibration set, so no finite threshold is claimed.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    cal = np.sort(finite_values(cal_scores))
    n = int(cal.size)
    if n == 0:
        return float("inf")
    k = int(ceil((n + 1) * (1.0 - float(alpha))))
    if k > n:
        return float("inf")
    return float(cal[max(k - 1, 0)])


def online_fire_mask(score: np.ndarray, tau: float) -> np.ndarray:
    """Strict online alarm mask: fire when finite score_t > tau."""
    s = np.asarray(score, dtype=float)
    return np.isfinite(s) & (s > float(tau))


def hit_mask(rca: np.ndarray, root_labels: np.ndarray, valid: np.ndarray, k: int) -> np.ndarray:
    """Whether RCA top-k contains a true root at each valid timestep."""
    rca = np.asarray(rca, dtype=float)
    root_labels = np.asarray(root_labels, dtype=bool)
    valid = np.asarray(valid, dtype=bool)
    hit = np.zeros(rca.shape[0], dtype=bool)
    pts = np.where(valid & np.isfinite(rca).all(axis=1))[0]
    if pts.size == 0:
        return hit
    kk = min(int(k), rca.shape[1])
    topk = np.argpartition(rca[pts], -kk, axis=1)[:, -kk:]
    hit[pts] = np.take_along_axis(root_labels[pts], topk, axis=1).any(axis=1)
    return hit


def jdl_cells(fired: np.ndarray, hit: np.ndarray, event: np.ndarray, normal: np.ndarray) -> dict[str, float]:
    """Project JDL confusion cells for a fired mask and a precomputed hit mask."""
    fired = np.asarray(fired, dtype=bool)
    hit = np.asarray(hit, dtype=bool)
    event = np.asarray(event, dtype=bool)
    normal = np.asarray(normal, dtype=bool)
    fired_event = fired & event
    miss = int((fired_event & ~hit).sum())
    tp = int((fired_event & hit).sum())
    fp = int((fired & normal).sum()) + miss
    fn = int((event & ~fired).sum()) + miss
    tn = int((normal & ~fired).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "jdl_precision": float(precision),
        "jdl_recall": float(recall),
        "jdl_f1": float(f1),
    }


def evaluate_online_gate(
    score: np.ndarray,
    cal_scores: np.ndarray,
    rca: np.ndarray,
    root_labels: np.ndarray,
    event: np.ndarray,
    normal: np.ndarray,
    alpha: float,
    ks: Iterable[int] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Evaluate one continuous-score gate under label-free online thresholding."""
    score = np.asarray(score, dtype=float)
    event = np.asarray(event, dtype=bool)
    normal = np.asarray(normal, dtype=bool)
    valid = event | normal
    tau = conformal_threshold(cal_scores, alpha)
    fired = online_fire_mask(score, tau) & valid
    n_total = int(valid.sum())
    n_event = int(event.sum())
    n_normal = int(normal.sum())
    n_fire = int(fired.sum())
    row: dict[str, float] = {
        "alpha": float(alpha),
        "threshold": float(tau),
        "n_cal": int(finite_values(cal_scores).size),
        "n_total": n_total,
        "n_event": n_event,
        "n_normal": n_normal,
        "n_fire": n_fire,
        "fire_rate": n_fire / n_total if n_total else 0.0,
        "calls_per_1k_steps": 1000.0 * n_fire / n_total if n_total else 0.0,
        "fpr_N": int((fired & normal).sum()) / n_normal if n_normal else 0.0,
        "trigger_recall_E": int((fired & event).sum()) / n_event if n_event else 0.0,
    }
    for k in ks:
        kk = int(k)
        hit = hit_mask(rca, root_labels, valid, kk)
        cells = jdl_cells(fired, hit, event, normal)
        row[f"tp@{kk}"] = cells["tp"]
        row[f"fp@{kk}"] = cells["fp"]
        row[f"fn@{kk}"] = cells["fn"]
        row[f"jdl_precision@{kk}"] = cells["jdl_precision"]
        row[f"jdl_recall@{kk}"] = cells["jdl_recall"]
        row[f"jdl_f1@{kk}"] = cells["jdl_f1"]
        row[f"useful_E@{kk}"] = cells["tp"] / n_event if n_event else 0.0
        row[f"jdl_call_precision@{kk}"] = cells["tp"] / n_fire if n_fire else 0.0
    return row


def evaluate_online_gate_fixed_threshold(
    score: np.ndarray,
    threshold: float,
    rca: np.ndarray,
    root_labels: np.ndarray,
    event: np.ndarray,
    normal: np.ndarray,
    ks: Iterable[int] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Evaluate one continuous-score gate with a pre-defined deployment threshold."""
    score = np.asarray(score, dtype=float)
    event = np.asarray(event, dtype=bool)
    normal = np.asarray(normal, dtype=bool)
    valid = event | normal
    tau = float(threshold)
    fired = online_fire_mask(score, tau) & valid
    n_total = int(valid.sum())
    n_event = int(event.sum())
    n_normal = int(normal.sum())
    n_fire = int(fired.sum())
    row: dict[str, float] = {
        "threshold": tau,
        "threshold_source": "fixed",
        "n_total": n_total,
        "n_event": n_event,
        "n_normal": n_normal,
        "n_fire": n_fire,
        "fire_rate": n_fire / n_total if n_total else 0.0,
        "calls_per_1k_steps": 1000.0 * n_fire / n_total if n_total else 0.0,
        "fpr_N": int((fired & normal).sum()) / n_normal if n_normal else 0.0,
        "trigger_recall_E": int((fired & event).sum()) / n_event if n_event else 0.0,
    }
    for k in ks:
        kk = int(k)
        hit = hit_mask(rca, root_labels, valid, kk)
        cells = jdl_cells(fired, hit, event, normal)
        row[f"tp@{kk}"] = cells["tp"]
        row[f"fp@{kk}"] = cells["fp"]
        row[f"fn@{kk}"] = cells["fn"]
        row[f"jdl_precision@{kk}"] = cells["jdl_precision"]
        row[f"jdl_recall@{kk}"] = cells["jdl_recall"]
        row[f"jdl_f1@{kk}"] = cells["jdl_f1"]
        row[f"useful_E@{kk}"] = cells["tp"] / n_event if n_event else 0.0
        row[f"jdl_call_precision@{kk}"] = cells["tp"] / n_fire if n_fire else 0.0
    return row
