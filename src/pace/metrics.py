"""Current-paper NDU, NDU+, EDU+, regret, LOFO, and Pareto metrics."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np


def family_ndu(
    jdr: np.ndarray,
    fpr: np.ndarray,
    alarm_price: float,
    silence_inclusive: bool = False,
) -> float:
    jdr = np.asarray(jdr, dtype=np.float64)
    fpr = np.asarray(fpr, dtype=np.float64)
    if jdr.shape != fpr.shape or jdr.size == 0:
        raise ValueError("jdr and fpr must be non-empty arrays with equal shape")
    value = float(np.max(jdr - float(alarm_price) * fpr))
    return max(value, 0.0) if silence_inclusive else value


def event_diagnosed_utility(
    diagnosed_fraction: np.ndarray,
    fpr: np.ndarray,
    alarm_price: float,
    silence_inclusive: bool = True,
) -> float:
    return family_ndu(diagnosed_fraction, fpr, alarm_price, silence_inclusive)


def family_first_mean(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("family-first mean requires finite family values")
    return float(array.mean())


def population_mean_sd(values: Iterable[float]) -> tuple[float, float]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("population summary requires finite values")
    return float(array.mean()), float(array.std(ddof=0))


def regret_by_method(values: Mapping[str, float]) -> dict[str, float]:
    if not values:
        raise ValueError("regret requires at least one method")
    champion = max(map(float, values.values()))
    return {method: champion - float(value) for method, value in values.items()}


def leave_one_family_out(
    family_values: Mapping[str, Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    if len(family_values) < 2:
        raise ValueError("LOFO requires at least two families")
    methods = set.intersection(*(set(values) for values in family_values.values()))
    if not methods:
        raise ValueError("LOFO families share no methods")
    output = {}
    for dropped in family_values:
        kept = [values for family, values in family_values.items() if family != dropped]
        output[dropped] = {
            method: float(np.mean([float(values[method]) for values in kept]))
            for method in sorted(methods)
        }
    return output


def capability_at_budget(
    alpha: np.ndarray,
    fpr: np.ndarray,
    jdr: np.ndarray,
    budget: float,
) -> tuple[float, float | None]:
    alpha = np.asarray(alpha, dtype=np.float64)
    fpr = np.asarray(fpr, dtype=np.float64)
    jdr = np.asarray(jdr, dtype=np.float64)
    if not (alpha.shape == fpr.shape == jdr.shape):
        raise ValueError("alpha, fpr, and jdr must have equal shape")
    feasible = np.isfinite(fpr) & np.isfinite(jdr) & (fpr <= float(budget))
    if not feasible.any():
        return 0.0, None
    indices = np.flatnonzero(feasible)
    best = int(indices[np.argmax(jdr[indices])])
    return float(jdr[best]), float(alpha[best])


def pareto_mask(fpr: np.ndarray, jdr: np.ndarray) -> np.ndarray:
    fpr = np.asarray(fpr, dtype=np.float64)
    jdr = np.asarray(jdr, dtype=np.float64)
    if fpr.shape != jdr.shape:
        raise ValueError("fpr and jdr must have equal shape")
    finite = np.isfinite(fpr) & np.isfinite(jdr)
    keep = finite.copy()
    for index in np.flatnonzero(finite):
        weak = (fpr <= fpr[index]) & (jdr >= jdr[index])
        strict = (fpr < fpr[index]) | (jdr > jdr[index])
        if np.any(finite & weak & strict):
            keep[index] = False
    return keep
