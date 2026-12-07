"""Two-Cost Net Diagnostic Utility, operating-level transfer, and exact paired tests.

Implements the paper's evaluation equations strictly after actions are frozen:
- ``U_k(alpha; lam, mu) = JDR@k - lam * FPR_N - mu * WFR@k``
- Own-envelope selection and leave-one-family-out (LOFO) operating-level transfer
  with deterministic smallest-alpha tie breaking
- Fault-period display precision ``DP@k = JDR@k / (JDR@k + WFR@k)`` (``NaN`` on all-Hold)
- Exact ``2^n`` two-sided Wilcoxon signed-rank test and Holm-Bonferroni adjustment
"""

from __future__ import annotations

from itertools import product
from typing import Iterable

import numpy as np


def two_cost_utility(
    jdr: np.ndarray | float,
    fpr: np.ndarray | float,
    wfr: np.ndarray | float,
    lam: float,
    mu: float,
) -> np.ndarray:
    """Compute Two-Cost Net Diagnostic Utility ``U_k = JDR - lam * FPR - mu * WFR``."""

    return (
        np.asarray(jdr, dtype=np.float64)
        - float(lam) * np.asarray(fpr, dtype=np.float64)
        - float(mu) * np.asarray(wfr, dtype=np.float64)
    )


def display_precision(jdr: np.ndarray | float, wfr: np.ndarray | float) -> np.ndarray:
    """Fault-period display precision ``JDR / (JDR + WFR)``; ``NaN`` when coverage is zero."""

    j = np.asarray(jdr, dtype=np.float64)
    w = np.asarray(wfr, dtype=np.float64)
    cov = j + w
    return np.divide(j, cov, out=np.full_like(cov, np.nan, dtype=np.float64), where=cov > 0.0)


def evaluate_action_matrix(
    actions: np.ndarray,
    event: np.ndarray,
    normal: np.ndarray,
    hit_k: np.ndarray,
    evaluation_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate already-frozen actions ``[n_alpha, T_test]`` against retrospective labels."""

    action = np.asarray(actions, dtype=bool)
    ev = np.asarray(event, dtype=bool)
    nm = np.asarray(normal, dtype=bool)
    hk = np.asarray(hit_k, dtype=bool)
    if action.ndim != 2:
        raise ValueError("actions must have shape [operating_point, time]")
    t_len = action.shape[1]
    mask = np.ones(t_len, dtype=bool) if evaluation_mask is None else np.asarray(evaluation_mask, dtype=bool)
    if any(arr.shape != (t_len,) for arr in (ev, nm, hk, mask)):
        raise ValueError("label and mask shapes must match action time axis")
    if np.any(ev & nm):
        raise ValueError("event and normal masks must be disjoint")

    ev_eval = ev & mask
    nm_eval = nm & mask
    if not ev_eval.any() or not nm_eval.any():
        raise ValueError("eligible streams require both fault and normal evaluation steps")

    frozen = action & mask[None, :]
    good = frozen & ev_eval[None, :] & hk[None, :]
    wrong = frozen & ev_eval[None, :] & (~hk[None, :])
    false = frozen & nm_eval[None, :]

    n_fault = float(ev_eval.sum())
    n_normal = float(nm_eval.sum())
    jdr = good.sum(axis=1, dtype=np.float64) / n_fault
    wfr = wrong.sum(axis=1, dtype=np.float64) / n_fault
    fpr = false.sum(axis=1, dtype=np.float64) / n_normal
    return {
        "jdr": jdr,
        "wfr": wfr,
        "fpr": fpr,
        "coverage": jdr + wfr,
        "dp": display_precision(jdr, wfr),
    }


def select_operating_index(alphas: np.ndarray, utilities: np.ndarray, tol: float = 1e-12) -> int:
    """Return maximizing alpha index with deterministic smallest-alpha tie breaking."""

    a = np.asarray(alphas, dtype=np.float64)
    u = np.asarray(utilities, dtype=np.float64)
    if a.shape != u.shape or a.ndim != 1 or not len(a):
        raise ValueError("alphas and utilities must be non-empty 1-D arrays of identical length")
    order = np.argsort(a, kind="mergesort")
    u_ord = u[order]
    max_val = np.nanmax(u_ord)
    best_pos = int(np.flatnonzero(u_ord >= max_val - float(tol))[0])
    return int(order[best_pos])


def select_own_envelope(
    alphas: np.ndarray,
    jdr: np.ndarray,
    fpr: np.ndarray,
    wfr: np.ndarray,
    lam: float,
    mu: float,
) -> dict[str, float]:
    """Select the utility-maximizing nominal level within one family curve."""

    u = two_cost_utility(jdr, fpr, wfr, lam, mu)
    idx = select_operating_index(alphas, u)
    return {
        "alpha": float(alphas[idx]),
        "jdr": float(jdr[idx]),
        "fpr": float(fpr[idx]),
        "wfr": float(wfr[idx]),
        "utility": float(u[idx]),
    }


def select_lofo_transfer(
    family_curves: dict[str, dict[str, np.ndarray]],
    alphas: np.ndarray,
    lam: float,
    mu: float,
) -> dict[str, dict[str, float]]:
    """Run equal-weight leave-one-family-out operating-level transfer across families."""

    families = sorted(family_curves)
    if len(families) < 2:
        raise ValueError("LOFO transfer requires at least two families")
    a = np.asarray(alphas, dtype=np.float64)
    results: dict[str, dict[str, float]] = {}
    for target in families:
        sources = [fam for fam in families if fam != target]
        source_u = np.mean(
            [
                two_cost_utility(
                    family_curves[fam]["jdr"],
                    family_curves[fam]["fpr"],
                    family_curves[fam]["wfr"],
                    lam,
                    mu,
                )
                for fam in sources
            ],
            axis=0,
        )
        idx = select_operating_index(a, source_u)
        tgt = family_curves[target]
        tgt_u = float(two_cost_utility(tgt["jdr"][idx], tgt["fpr"][idx], tgt["wfr"][idx], lam, mu))
        results[target] = {
            "alpha": float(a[idx]),
            "jdr": float(tgt["jdr"][idx]),
            "fpr": float(tgt["fpr"][idx]),
            "wfr": float(tgt["wfr"][idx]),
            "utility": tgt_u,
        }
    return results


def matched_fpr_interpolate(
    fpr_curve: np.ndarray,
    metric_curve: np.ndarray,
    target_fpr: float,
) -> float:
    """Strictly in-range linear interpolation along a realized-FPR curve (no extrapolation)."""

    x = np.asarray(fpr_curve, dtype=np.float64)
    y = np.asarray(metric_curve, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 2:
        return float("nan")
    xv, yv = x[valid], y[valid]
    if target_fpr < xv.min() or target_fpr > xv.max():
        return float("nan")
    order = np.argsort(xv, kind="mergesort")
    xs, ys = xv[order], yv[order]
    # Deduplicate identical FPR points by taking mean metric value
    uniq_x, inv = np.unique(xs, return_inverse=True)
    uniq_y = np.array([ys[inv == i].mean() for i in range(len(uniq_x))], dtype=np.float64)
    if len(uniq_x) == 1:
        return float(uniq_y[0]) if np.isclose(target_fpr, uniq_x[0]) else float("nan")
    return float(np.interp(target_fpr, uniq_x, uniq_y))


def exact_wilcoxon_signed_rank(diffs: Iterable[float], zero_tol: float = 1e-12) -> tuple[float, float, int]:
    """Exact two-sided Wilcoxon signed-rank test via complete ``2^k`` sign enumeration."""

    arr = np.asarray(list(diffs), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    nz = arr[np.abs(arr) > float(zero_tol)]
    k = len(nz)
    if k == 0:
        return 0.0, 1.0, 0
    abs_vals = np.abs(nz)
    order = np.argsort(abs_vals)
    ranks = np.empty(k, dtype=np.float64)
    i = 0
    while i < k:
        j = i
        while j + 1 < k and np.isclose(abs_vals[order[j + 1]], abs_vals[order[i]], atol=1e-12):
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    w_plus = float(ranks[nz > 0].sum())
    total_rank = float(ranks.sum())
    w_stat = min(w_plus, total_rank - w_plus)
    extreme = 0
    for signs in product((-1, 1), repeat=k):
        s_plus = float(sum(r for r, s in zip(ranks, signs) if s > 0))
        s_min = min(s_plus, total_rank - s_plus)
        if s_min <= w_stat + 1e-12:
            extreme += 1
    p_value = float(extreme) / float(2**k)
    return w_stat, min(p_value, 1.0), k


def holm_bonferroni_adjust(p_values: Iterable[float]) -> np.ndarray:
    """Step-down Holm-Bonferroni family-wise error adjustment."""

    p = np.asarray(list(p_values), dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p[idx]) * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted
