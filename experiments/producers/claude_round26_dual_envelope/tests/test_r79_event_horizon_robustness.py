from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r79_event_horizon_robustness import (  # noqa: E402
    HorizonAccumulator,
    family_first_from_active_values,
    first_correct_offsets,
    fixed_horizon_event_outcomes,
    select_horizon_policy,
    summarize_horizon_curves,
    restricted_delays,
)


def test_event_hit_respects_horizon_boundaries() -> None:
    event_ids = np.asarray([-1, 1, 1, 1, 1, 2, 2], dtype=int)
    correct_fire = np.asarray([0, 0, 0, 1, 0, 0, 1], dtype=bool)

    assert fixed_horizon_event_outcomes(event_ids, correct_fire, horizon=2) == {
        1: False,
        2: True,
    }
    assert fixed_horizon_event_outcomes(event_ids, correct_fire, horizon=3) == {
        1: True,
        2: True,
    }


def test_first_correct_offsets_use_event_local_time_and_short_events() -> None:
    event_ids = np.asarray([4, 4, 4, -1, 9], dtype=int)
    correct_fire = np.asarray([0, 1, 0, 1, 0], dtype=bool)

    assert first_correct_offsets(event_ids, correct_fire) == {4: 1, 9: None}
    assert fixed_horizon_event_outcomes(event_ids, correct_fire, horizon=20) == {
        4: True,
        9: False,
    }


def test_restricted_delay_censors_undiagnosed_and_late_hits() -> None:
    offsets = {1: 2, 2: None, 3: 0, 4: 8}

    assert restricted_delays(offsets, horizon=5) == [2, 5, 0, 5]


def test_metric_functions_reject_invalid_shapes_and_horizons() -> None:
    with np.testing.assert_raises(ValueError):
        first_correct_offsets(np.asarray([1, 1]), np.asarray([True]))
    with np.testing.assert_raises(ValueError):
        fixed_horizon_event_outcomes(
            np.asarray([1]), np.asarray([True]), horizon=0
        )
    with np.testing.assert_raises(ValueError):
        restricted_delays({1: None}, horizon=0)


def test_family_first_no_fire_floor_precedes_macro_average() -> None:
    active_values = np.asarray([-0.2, 0.4], dtype=float)

    assert family_first_from_active_values(active_values) == 0.2
    assert family_first_from_active_values(active_values) != max(
        0.0, float(active_values.mean())
    )


def test_select_horizon_policy_returns_utility_coverage_delay_and_index() -> None:
    edr = np.asarray([0.2, 0.5, 0.7])
    fpr = np.asarray([0.01, 0.20, 0.60])
    delay = np.asarray([18.0, 9.0, 4.0])

    selected = select_horizon_policy(edr, fpr, delay, alarm_price=1.0)

    assert selected == {
        "active_utility": 0.3,
        "ndu_plus": 0.3,
        "coverage": 0.5,
        "restricted_delay": 9.0,
        "index": 1,
    }


def test_select_horizon_policy_keeps_selected_active_policy_when_negative() -> None:
    selected = select_horizon_policy(
        np.asarray([0.1, 0.2]),
        np.asarray([0.4, 0.8]),
        np.asarray([5.0, 2.0]),
        alarm_price=1.0,
    )

    assert selected["active_utility"] == -0.3
    assert selected["ndu_plus"] == 0.0
    assert selected["index"] == 0


def test_horizon_accumulator_uses_stream_mean_fpr_and_pooled_events() -> None:
    accumulator = HorizonAccumulator(alphas=(0.5, 0.7), horizons=(1, 2))
    score = np.asarray([0.9, 0.8, 0.6, 0.6, 0.4])
    event_mask = np.asarray([0, 1, 1, 0, 1], dtype=bool)
    normal_mask = ~event_mask
    hit3 = np.asarray([0, 0, 1, 0, 1], dtype=bool)

    accumulator.add(
        stream_id="stream-a",
        score=score,
        calibration=np.asarray([0.0, 1.0]),
        event_mask=event_mask,
        normal_mask=normal_mask,
        hit3=hit3,
        evaluation_mask=np.ones(5, dtype=bool),
        conformal=lambda _calibration, alpha: alpha,
        event_ids=lambda mask: (
            np.asarray([-1, 0, 0, -1, 1], dtype=int),
            2,
        ),
    )

    horizon_1 = accumulator.arrays(horizon=1)
    horizon_2 = accumulator.arrays(horizon=2)
    np.testing.assert_allclose(horizon_1["fpr"], [1.0, 0.5])
    np.testing.assert_allclose(horizon_1["edr"], [0.0, 0.0])
    np.testing.assert_allclose(horizon_1["restricted_delay"], [1.0, 1.0])
    np.testing.assert_allclose(horizon_2["edr"], [0.5, 0.0])
    np.testing.assert_allclose(horizon_2["restricted_delay"], [1.5, 2.0])


def test_horizon_accumulator_no_fire_retains_exact_panel_denominators() -> None:
    accumulator = HorizonAccumulator(alphas=(0.5,), horizons=(2,))
    event_mask = np.asarray([0, 1, 1, 0, 1], dtype=bool)
    normal_mask = ~event_mask
    accumulator.add_no_fire(
        stream_id="silent",
        event_mask=event_mask,
        normal_mask=normal_mask,
        evaluation_mask=np.ones(5, dtype=bool),
        n_events=2,
    )

    arrays = accumulator.arrays(horizon=2)
    assert accumulator.stream_ids == {"silent"}
    np.testing.assert_allclose(arrays["fpr"], [0.0])
    np.testing.assert_allclose(arrays["edr"], [0.0])
    np.testing.assert_allclose(arrays["restricted_delay"], [2.0])


def test_horizon_accumulator_rejects_duplicates_and_unknown_horizon() -> None:
    accumulator = HorizonAccumulator(alphas=(0.5,), horizons=(2,))
    kwargs = dict(
        stream_id="silent",
        event_mask=np.asarray([1, 0], dtype=bool),
        normal_mask=np.asarray([0, 1], dtype=bool),
        evaluation_mask=np.ones(2, dtype=bool),
        n_events=1,
    )
    accumulator.add_no_fire(**kwargs)
    with np.testing.assert_raises(ValueError):
        accumulator.add_no_fire(**kwargs)
    with np.testing.assert_raises(ValueError):
        accumulator.arrays(horizon=5)


def test_curve_summary_is_family_first_and_retains_selected_diagnostics() -> None:
    curves = {
        ("42", "A", "PACE"): {
            5: {
                "edr": np.asarray([0.2, 0.4]),
                "fpr": np.asarray([0.1, 0.3]),
                "restricted_delay": np.asarray([4.0, 2.0]),
            }
        },
        ("42", "B", "PACE"): {
            5: {
                "edr": np.asarray([0.0, 0.1]),
                "fpr": np.asarray([0.5, 0.8]),
                "restricted_delay": np.asarray([5.0, 3.0]),
            }
        },
    }

    by_family, macro = summarize_horizon_curves(
        curves=curves,
        labels=(("42", "PACE"),),
        families=("A", "B"),
        alphas=(0.01, 0.02),
        horizons=(5,),
        alarm_prices=(1.0,),
    )

    assert len(by_family) == 2
    assert by_family[0]["selected_alpha"] == 0.01
    assert by_family[0]["active_utility"] == 0.1
    assert by_family[0]["ndu_plus"] == 0.1
    assert by_family[1]["active_utility"] == -0.5
    assert by_family[1]["ndu_plus"] == 0.0
    assert macro == [
        {
            "training_seed": "42",
            "method": "PACE",
            "horizon": 5,
            "alarm_price": 1.0,
            "active_utility": -0.2,
            "hedu_plus": 0.05,
            "selected_coverage": 0.1,
            "selected_restricted_delay": 4.5,
            "n_families": 2,
        }
    ]
