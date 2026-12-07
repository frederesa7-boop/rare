"""Past-only scalar exposure gates used by RARE branches and gate controls.

All sequential policies expose ``step(score_t)`` and never inspect fault masks,
root-cause labels, or future scores. ``FixedQuantileGate`` powers both the
Historical Context and Global Anchor branches; ``RollingQuantileGate`` (window
512) powers the Local Adaptive branch; ``CusumGate``, ``AdaptiveConformalGate``,
``split_conformal_actions``, and ``sprt_actions`` implement the four gating
controls evaluated in the RARE manuscript.
"""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass
from math import ceil
import math
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class GateStep:
    fire: bool
    threshold: float
    state: float


@dataclass(frozen=True)
class GateTrace:
    fire: np.ndarray
    threshold: np.ndarray
    state: np.ndarray
    metadata: dict


@dataclass(frozen=True)
class GridGateTrace:
    fire: np.ndarray
    threshold: np.ndarray
    state: np.ndarray


def _finite(values: Iterable[float]) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.float64).reshape(-1)
    return array[np.isfinite(array)]


def upper_order_statistic(values: Iterable[float], alpha: float) -> float:
    """Finite-sample upper order statistic; insufficient support fails closed (``inf``)."""

    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    ordered = np.sort(_finite(values))
    if not len(ordered):
        return float("inf")
    rank = int(ceil((len(ordered) + 1) * (1.0 - float(alpha))))
    if rank > len(ordered):
        return float("inf")
    return float(ordered[max(rank - 1, 0)])


class _SortedWindow:
    """Bounded FIFO window with O(log W) order-statistic updates."""

    def __init__(self, seed: Iterable[float], size: int):
        self.size = int(size)
        self.queue = deque(float(value) for value in seed)
        self.ordered = sorted(self.queue)

    def append(self, value: float) -> None:
        if len(self.queue) == self.size:
            old = self.queue.popleft()
            self.ordered.pop(bisect_left(self.ordered, old))
        self.queue.append(float(value))
        insort(self.ordered, float(value))

    def threshold(self, alpha: float) -> float:
        count = len(self.ordered)
        if not count:
            return float("inf")
        rank = int(ceil((count + 1) * (1.0 - float(alpha))))
        if rank > count:
            return float("inf")
        return float(self.ordered[max(rank - 1, 0)])

    def __len__(self) -> int:
        return len(self.queue)


class _GateBase:
    name = "base"

    def __init__(self, calibration: Iterable[float], alpha: float):
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must lie strictly between zero and one")
        self._calibration = _finite(calibration)
        self.alpha = float(alpha)
        self.calibration_failed = not len(self._calibration)
        self._fit = {"alpha": self.alpha, "n_calibration": int(len(self._calibration))}

    @property
    def metadata(self) -> dict:
        return {
            "policy": self.name,
            "calibration_failed": bool(self.calibration_failed),
            "fit": dict(self._fit),
        }

    def reset(self) -> None:
        raise NotImplementedError

    def step(self, score: float) -> GateStep:
        raise NotImplementedError


class FixedQuantileGate(_GateBase):
    """Frozen empirical-quantile threshold fitted on pre-test calibration only."""

    name = "GlobalQuantile"

    def __init__(self, calibration: Iterable[float], alpha: float):
        super().__init__(calibration, alpha)
        self._threshold = upper_order_statistic(self._calibration, self.alpha)
        self._fit["threshold"] = self._threshold

    def reset(self) -> None:
        return None

    def step(self, score: float) -> GateStep:
        value = float(score)
        fire = bool(np.isfinite(value) and value > self._threshold)
        return GateStep(fire, self._threshold, 0.0)


class RollingQuantileGate(_GateBase):
    """Quantile of strictly prior finite scores (Local Adaptive branch, W=512)."""

    name = "LocalAdaptive"

    def __init__(self, calibration: Iterable[float], alpha: float, window: int = 512):
        if int(window) < 1:
            raise ValueError("window must be positive")
        super().__init__(calibration, alpha)
        self.window = int(window)
        self._seed = self._calibration[-self.window :].copy()
        self._fit["window"] = self.window
        self.reset()

    def reset(self) -> None:
        self._history = _SortedWindow(self._seed, self.window)

    def step(self, score: float) -> GateStep:
        if self.calibration_failed:
            return GateStep(False, float("inf"), float(len(self._history)))
        threshold = self._history.threshold(self.alpha)
        value = float(score)
        fire = bool(np.isfinite(value) and value > threshold)
        if np.isfinite(value):
            self._history.append(value)
        return GateStep(fire, threshold, float(len(self._history)))


class AdaptiveConformalGate(_GateBase):
    """ACI-style adaptive miscoverage update on a scalar score stream."""

    name = "ACI"

    def __init__(
        self,
        calibration: Iterable[float],
        alpha: float,
        gamma: float = 0.01,
        window: int = 512,
    ):
        if not 0.0 < float(gamma) <= 1.0:
            raise ValueError("gamma must lie in (0, 1]")
        if int(window) < 1:
            raise ValueError("window must be positive")
        super().__init__(calibration, alpha)
        self.gamma = float(gamma)
        self.window = int(window)
        self._seed = self._calibration[-self.window :].copy()
        self._fit.update({"gamma": self.gamma, "window": self.window})
        self.reset()

    def reset(self) -> None:
        self._history = _SortedWindow(self._seed, self.window)
        self._adaptive_alpha = self.alpha

    def step(self, score: float) -> GateStep:
        if self.calibration_failed:
            return GateStep(False, float("inf"), self._adaptive_alpha)
        alpha_t = float(self._adaptive_alpha)
        threshold = self._history.threshold(alpha_t)
        value = float(score)
        fire = bool(np.isfinite(value) and value > threshold)
        self._adaptive_alpha = float(
            np.clip(alpha_t + self.gamma * (self.alpha - float(fire)), 1e-6, 0.5)
        )
        if np.isfinite(value):
            self._history.append(value)
        return GateStep(fire, threshold, alpha_t)


class CusumGate(_GateBase):
    """One-sided upper CUSUM normalized and thresholded from calibration only."""

    name = "CUSUM"

    def __init__(
        self,
        calibration: Iterable[float],
        alpha: float,
        reference: float = 0.5,
    ):
        if float(reference) < 0.0:
            raise ValueError("reference must be non-negative")
        super().__init__(calibration, alpha)
        self.reference = float(reference)
        if self.calibration_failed:
            self.location = 0.0
            self.scale = 1.0
            self._threshold = float("inf")
        else:
            self.location = float(np.mean(self._calibration))
            self.scale = float(np.std(self._calibration))
            if not np.isfinite(self.scale) or self.scale <= 1e-12:
                q75, q25 = np.quantile(self._calibration, [0.75, 0.25])
                self.scale = max(float(q75 - q25) / 1.349, 1e-9)
            statistic = 0.0
            path = []
            for value in self._calibration:
                z_value = (float(value) - self.location) / self.scale
                statistic = max(0.0, statistic + z_value - self.reference)
                path.append(statistic)
            self._threshold = upper_order_statistic(path, self.alpha)
        self._fit.update(
            {
                "location": self.location,
                "scale": self.scale,
                "reference": self.reference,
                "threshold": self._threshold,
            }
        )
        self.reset()

    def reset(self) -> None:
        self._statistic = 0.0

    def step(self, score: float) -> GateStep:
        if self.calibration_failed:
            return GateStep(False, float("inf"), self._statistic)
        value = float(score)
        if not np.isfinite(value):
            return GateStep(False, self._threshold, self._statistic)
        z_value = (value - self.location) / self.scale
        self._statistic = max(0.0, self._statistic + z_value - self.reference)
        state = float(self._statistic)
        fire = bool(state > self._threshold)
        if fire:
            self._statistic = 0.0
        return GateStep(fire, self._threshold, state)


def replay_gate(
    policy: _GateBase,
    scores: Iterable[float],
    reset_points: Iterable[int] = (),
) -> GateTrace:
    """Consume one score stream once in chronological order and freeze actions."""

    resets = {int(index) for index in reset_points}
    fire: list[bool] = []
    threshold: list[float] = []
    state: list[float] = []
    for index, score in enumerate(scores):
        if index in resets:
            policy.reset()
        result = policy.step(float(score))
        fire.append(result.fire)
        threshold.append(result.threshold)
        state.append(result.state)
    return GateTrace(
        fire=np.asarray(fire, dtype=bool),
        threshold=np.asarray(threshold, dtype=np.float64),
        state=np.asarray(state, dtype=np.float64),
        metadata=policy.metadata,
    )


def replay_gate_grid(
    policy_type,
    calibration: Iterable[float],
    alphas: Iterable[float],
    scores: Iterable[float],
    reset_points: Iterable[int] = (),
    **options,
) -> GridGateTrace:
    """Replay a predeclared alpha grid in one chronological pass."""

    alpha = np.asarray(list(alphas), dtype=np.float64)
    if alpha.ndim != 1 or not len(alpha) or np.any((alpha <= 0.0) | (alpha >= 1.0)):
        raise ValueError("alphas must be a non-empty one-dimensional array in (0, 1)")
    calibration_array = _finite(calibration)
    reset_set = {int(index) for index in reset_points}
    fire_columns: list[np.ndarray] = []
    threshold_columns: list[np.ndarray] = []
    state_columns: list[np.ndarray] = []

    if policy_type is FixedQuantileGate:
        thresholds = np.asarray(
            [upper_order_statistic(calibration_array, value) for value in alpha]
        )
        for score in scores:
            value = float(score)
            fired = np.isfinite(value) & (value > thresholds)
            fire_columns.append(np.asarray(fired, dtype=bool))
            threshold_columns.append(thresholds.copy())
            state_columns.append(np.zeros(len(alpha), dtype=np.float64))

    elif policy_type in (RollingQuantileGate, AdaptiveConformalGate):
        window = int(options.get("window", 512))
        if window < 1:
            raise ValueError("window must be positive")
        seed = calibration_array[-window:].copy()
        history = _SortedWindow(seed, window)
        adaptive = alpha.copy()
        gamma = float(options.get("gamma", 0.01))
        if policy_type is AdaptiveConformalGate and not 0.0 < gamma <= 1.0:
            raise ValueError("gamma must lie in (0, 1]")
        for index, score in enumerate(scores):
            if index in reset_set:
                history = _SortedWindow(seed, window)
                adaptive = alpha.copy()
            current_alpha = adaptive if policy_type is AdaptiveConformalGate else alpha
            thresholds = np.asarray(
                [history.threshold(float(value)) for value in current_alpha],
                dtype=np.float64,
            )
            value = float(score)
            fired = np.isfinite(value) & (value > thresholds)
            fire_columns.append(np.asarray(fired, dtype=bool))
            threshold_columns.append(thresholds)
            if policy_type is AdaptiveConformalGate:
                state_columns.append(adaptive.copy())
                adaptive = np.clip(adaptive + gamma * (alpha - fired.astype(float)), 1e-6, 0.5)
            else:
                state_columns.append(
                    np.full(len(alpha), min(len(history) + int(np.isfinite(value)), window))
                )
            if np.isfinite(value):
                history.append(value)

    elif policy_type is CusumGate:
        reference = float(options.get("reference", 0.5))
        probes = [CusumGate(calibration_array, float(value), reference=reference) for value in alpha]
        thresholds = np.asarray([probe._threshold for probe in probes], dtype=np.float64)
        location = probes[0].location
        scale = probes[0].scale
        failed = probes[0].calibration_failed
        statistic = np.zeros(len(alpha), dtype=np.float64)
        for index, score in enumerate(scores):
            if index in reset_set:
                statistic.fill(0.0)
            value = float(score)
            if failed or not np.isfinite(value):
                fired = np.zeros(len(alpha), dtype=bool)
                state = statistic.copy()
            else:
                z_value = (value - location) / scale
                statistic = np.maximum(0.0, statistic + z_value - reference)
                state = statistic.copy()
                fired = statistic > thresholds
                statistic[fired] = 0.0
            fire_columns.append(fired)
            threshold_columns.append(thresholds.copy())
            state_columns.append(state)
    else:
        raise ValueError("unsupported policy type")

    if not fire_columns:
        shape = (len(alpha), 0)
        return GridGateTrace(
            np.empty(shape, dtype=bool),
            np.empty(shape, dtype=np.float64),
            np.empty(shape, dtype=np.float64),
        )
    return GridGateTrace(
        fire=np.stack(fire_columns, axis=1),
        threshold=np.stack(threshold_columns, axis=1),
        state=np.stack(state_columns, axis=1),
    )


def _validated_slice(score: np.ndarray, a: int, b: int, alphas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(score, dtype=np.float64).reshape(-1)
    alpha = np.asarray(alphas, dtype=np.float64).reshape(-1)
    if not 0 <= int(a) < int(b) <= len(values):
        raise ValueError("invalid calibration bounds")
    if not len(alpha) or np.any(~np.isfinite(alpha)) or np.any((alpha <= 0.0) | (alpha >= 1.0)):
        raise ValueError("alphas must be finite and lie in (0, 1)")
    return values, alpha


def split_conformal_actions(
    score: np.ndarray,
    *,
    a: int,
    b: int,
    alphas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Freeze untrimmed finite-sample split-conformal thresholds on ``[a, b)``."""

    values, alpha = _validated_slice(score, a, b, alphas)
    thresholds = np.asarray(
        [upper_order_statistic(values[int(a) : int(b)], value) for value in alpha],
        dtype=np.float64,
    )
    suffix = values[int(b) :]
    actions = np.isfinite(suffix)[None, :] & (suffix[None, :] > thresholds[:, None])
    return actions, thresholds


def sprt_actions(
    score: np.ndarray,
    *,
    a: int,
    b: int,
    alphas: np.ndarray,
    p0: float = 0.05,
    p1: float = 0.20,
    beta: float = 0.10,
    exceedance_alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Replay a reset-after-decision Bernoulli SPRT from calibration exceedances."""

    values, alpha = _validated_slice(score, a, b, alphas)
    if not 0.0 < float(p0) < float(p1) < 1.0:
        raise ValueError("require 0 < p0 < p1 < 1")
    if not 0.0 < float(beta) < 1.0 or not 0.0 < float(exceedance_alpha) < 1.0:
        raise ValueError("beta and exceedance_alpha must lie in (0, 1)")
    threshold = upper_order_statistic(values[int(a) : int(b)], float(exceedance_alpha))
    suffix = values[int(b) :]
    actions = np.zeros((len(alpha), len(suffix)), dtype=bool)
    states = np.zeros((len(alpha), len(suffix)), dtype=np.float64)
    statistic = np.zeros(len(alpha), dtype=np.float64)
    upper = np.log((1.0 - float(beta)) / alpha)
    lower = np.log(float(beta) / (1.0 - alpha))
    hit_increment = math.log(float(p1) / float(p0))
    miss_increment = math.log((1.0 - float(p1)) / (1.0 - float(p0)))
    for index, value in enumerate(suffix):
        if not np.isfinite(value) or not np.isfinite(threshold):
            states[:, index] = statistic
            continue
        statistic += hit_increment if value > threshold else miss_increment
        states[:, index] = statistic
        fired = statistic >= upper
        accepted_normal = statistic <= lower
        actions[:, index] = fired
        statistic[fired | accepted_normal] = 0.0
    return actions, states, threshold
