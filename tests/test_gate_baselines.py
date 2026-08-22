from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pace.gates import (  # noqa: E402
    AdaptiveConformalGate,
    CusumGate,
    FixedQuantileGate,
    RollingQuantileGate,
    replay_gate,
    replay_gate_grid,
)


POLICIES = (FixedQuantileGate, RollingQuantileGate, AdaptiveConformalGate, CusumGate)


class SinglePassScores:
    """Iterable-only source: a replay implementation cannot index future values."""

    def __init__(self, values):
        self._values = tuple(float(value) for value in values)
        self.iterations = 0

    def __iter__(self):
        if self.iterations:
            raise AssertionError("score source was replayed more than once")
        self.iterations += 1
        yield from self._values


def _policy(policy_type, calibration, alpha=0.1):
    if policy_type is RollingQuantileGate:
        return policy_type(calibration, alpha, window=32)
    if policy_type is AdaptiveConformalGate:
        return policy_type(calibration, alpha, gamma=0.02, window=128)
    if policy_type is CusumGate:
        return policy_type(calibration, alpha, reference=0.5)
    return policy_type(calibration, alpha)


def test_every_policy_accepts_only_score_and_calibration_not_labels():
    forbidden = {"label", "labels", "event", "fault", "root", "onset", "detector"}
    for policy_type in POLICIES:
        init_names = set(inspect.signature(policy_type).parameters)
        step_names = set(inspect.signature(policy_type.step).parameters)
        assert not any(any(token in name.lower() for token in forbidden) for name in init_names)
        assert not any(any(token in name.lower() for token in forbidden) for name in step_names)


def test_replay_consumes_an_iterable_once_and_has_aligned_trace():
    calibration = np.linspace(-2.0, 2.0, 101)
    scores = SinglePassScores([0.0, 0.5, 3.0, np.nan, -1.0])
    trace = replay_gate(RollingQuantileGate(calibration, 0.1, window=16), scores)
    assert scores.iterations == 1
    assert trace.fire.shape == (5,)
    assert trace.threshold.shape == (5,)
    assert trace.state.shape == (5,)
    assert not trace.fire[3]


def test_current_score_never_changes_its_own_threshold():
    calibration = np.linspace(-1.0, 1.0, 200)
    original = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    changed = original.copy()
    changed[2] = 1_000_000.0
    for policy_type in (RollingQuantileGate, AdaptiveConformalGate, CusumGate):
        left = replay_gate(_policy(policy_type, calibration), original)
        right = replay_gate(_policy(policy_type, calibration), changed)
        assert left.threshold[2] == right.threshold[2]


def test_future_suffix_cannot_change_past_actions_or_thresholds():
    calibration = np.linspace(-2.0, 2.0, 300)
    prefix = np.array([0.0, 0.2, 0.4, 1.0, -0.2])
    left_scores = np.r_[prefix, np.zeros(20)]
    right_scores = np.r_[prefix, np.full(20, 10_000.0)]
    for policy_type in POLICIES:
        left = replay_gate(_policy(policy_type, calibration), left_scores)
        right = replay_gate(_policy(policy_type, calibration), right_scores)
        np.testing.assert_array_equal(left.fire[: len(prefix)], right.fire[: len(prefix)])
        np.testing.assert_allclose(
            left.threshold[: len(prefix)], right.threshold[: len(prefix)], equal_nan=True
        )


def test_case_reset_matches_independent_replay():
    calibration = np.linspace(-2.0, 2.0, 300)
    first = np.array([0.0, 0.5, 4.0, -0.5, 0.2])
    second = np.array([0.1, 0.3, 3.5, -0.1])
    combined = np.r_[first, second]
    for policy_type in (RollingQuantileGate, AdaptiveConformalGate, CusumGate):
        joined = replay_gate(
            _policy(policy_type, calibration), combined, reset_points={len(first)}
        )
        separate = replay_gate(_policy(policy_type, calibration), second)
        np.testing.assert_array_equal(joined.fire[len(first) :], separate.fire)
        np.testing.assert_allclose(
            joined.threshold[len(first) :], separate.threshold, equal_nan=True
        )
        np.testing.assert_allclose(joined.state[len(first) :], separate.state, equal_nan=True)


def test_replay_is_deterministic_and_fit_metadata_ignores_test_suffix():
    calibration = np.linspace(-3.0, 3.0, 501)
    rng = np.random.default_rng(7)
    scores = rng.normal(size=400)
    changed = scores.copy()
    changed[200:] += 50.0
    for policy_type in POLICIES:
        first = replay_gate(_policy(policy_type, calibration), scores)
        second = replay_gate(_policy(policy_type, calibration), scores)
        changed_trace = replay_gate(_policy(policy_type, calibration), changed)
        np.testing.assert_array_equal(first.fire, second.fire)
        np.testing.assert_allclose(first.threshold, second.threshold, equal_nan=True)
        assert first.metadata["fit"] == changed_trace.metadata["fit"]


def test_all_normal_stationary_stream_is_non_degenerate_and_calibrated_broadly():
    rng = np.random.default_rng(19)
    calibration = rng.normal(size=2_000)
    scores = rng.normal(size=4_000)
    for policy_type in POLICIES:
        trace = replay_gate(_policy(policy_type, calibration, alpha=0.1), scores)
        rate = float(trace.fire.mean())
        assert 0.0 < rate < 0.5, (policy_type.__name__, rate)


def test_distribution_shift_changes_online_behavior_without_lookahead():
    rng = np.random.default_rng(23)
    calibration = rng.normal(size=2_000)
    scores = np.r_[rng.normal(size=500), rng.normal(loc=3.0, size=500)]
    for policy_type in POLICIES:
        trace = replay_gate(_policy(policy_type, calibration, alpha=0.05), scores)
        pre = float(trace.fire[:500].mean())
        early_shift = float(trace.fire[500:550].mean())
        assert early_shift > pre, (policy_type.__name__, pre, early_shift)


def test_invalid_calibration_fails_closed():
    calibration = np.array([np.nan, np.inf, -np.inf])
    scores = np.array([1.0, 10.0, 100.0])
    for policy_type in POLICIES:
        trace = replay_gate(_policy(policy_type, calibration), scores)
        assert not trace.fire.any()
        assert np.isinf(trace.threshold).all()
        assert trace.metadata["calibration_failed"] is True


def test_grid_replay_exactly_matches_independent_scalar_policies():
    calibration = np.linspace(-2.0, 2.0, 301)
    scores = np.array([0.0, 0.2, 2.5, -1.0, np.nan, 4.0, 0.1])
    alphas = np.array([0.01, 0.05, 0.20])
    cases = (
        (FixedQuantileGate, {}),
        (RollingQuantileGate, {"window": 32}),
        (AdaptiveConformalGate, {"gamma": 0.02, "window": 64}),
        (CusumGate, {"reference": 0.5}),
    )
    for policy_type, options in cases:
        grid = replay_gate_grid(policy_type, calibration, alphas, scores, **options)
        for index, alpha in enumerate(alphas):
            scalar = replay_gate(policy_type(calibration, float(alpha), **options), scores)
            np.testing.assert_array_equal(grid.fire[index], scalar.fire)
            np.testing.assert_allclose(
                grid.threshold[index], scalar.threshold, equal_nan=True
            )
            np.testing.assert_allclose(grid.state[index], scalar.state, equal_nan=True)
