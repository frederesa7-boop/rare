from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r80_same_input_fullpanel import (  # noqa: E402
    SameEvidenceAccumulator,
    _pace_score,
    summarize_same_evidence_curves,
)


def test_same_evidence_accumulator_averages_stream_curves() -> None:
    accumulator = SameEvidenceAccumulator(n_alpha=2)
    accumulator.add("a", np.asarray([0.2, 0.4]), np.asarray([0.1, 0.3]))
    accumulator.add("b", np.asarray([0.0, 0.2]), np.asarray([0.3, 0.1]))

    arrays = accumulator.arrays()
    np.testing.assert_allclose(arrays["jdr"], [0.1, 0.3])
    np.testing.assert_allclose(arrays["fpr"], [0.2, 0.2])
    with np.testing.assert_raises(ValueError):
        accumulator.add("a", np.zeros(2), np.zeros(2))


def test_same_evidence_summary_reports_active_and_family_first_plus() -> None:
    curves = {
        ("A", "PACE"): {
            "jdr": np.asarray([0.2, 0.4]),
            "fpr": np.asarray([0.1, 0.3]),
        },
        ("B", "PACE"): {
            "jdr": np.asarray([0.0, 0.1]),
            "fpr": np.asarray([0.5, 0.8]),
        },
    }

    by_family, macro = summarize_same_evidence_curves(
        curves=curves,
        methods=("PACE",),
        families=("A", "B"),
        alphas=(0.01, 0.02),
        alarm_prices=(1.0,),
    )

    assert by_family == [
        {
            "dataset_family": "A",
            "method": "PACE",
            "alarm_price": 1.0,
            "selected_alpha": 0.01,
            "selected_jdr": 0.2,
            "selected_fpr": 0.1,
            "active_NDU": 0.1,
            "NDU_plus": 0.1,
        },
        {
            "dataset_family": "B",
            "method": "PACE",
            "alarm_price": 1.0,
            "selected_alpha": 0.01,
            "selected_jdr": 0.0,
            "selected_fpr": 0.5,
            "active_NDU": -0.5,
            "NDU_plus": 0.0,
        },
    ]
    assert macro == [
        {
            "method": "PACE",
            "metric": "active_NDU",
            "alarm_price": 1.0,
            "utility": -0.2,
            "covered_families": 2,
        },
        {
            "method": "PACE",
            "metric": "NDU_plus",
            "alarm_price": 1.0,
            "utility": 0.05,
            "covered_families": 2,
        },
    ]


def test_pace_score_validates_the_requested_seed(tmp_path: Path) -> None:
    path = tmp_path / "stream__r55.npz"
    np.savez_compressed(
        path,
        ratio_notrend=np.asarray([0.1, 0.2], dtype=np.float32),
        meta_json=json.dumps({"stream_id": "stream", "training_seed": 43}),
    )

    score = _pace_score(path, "stream", 2, expected_seed=43)
    np.testing.assert_allclose(score, [0.1, 0.2])
    with np.testing.assert_raises(ValueError):
        _pace_score(path, "stream", 2, expected_seed=42)
