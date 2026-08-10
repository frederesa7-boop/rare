from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r81_same_evidence_three_seed import aggregate_seed_results  # noqa: E402


METHODS = ("PACE", "GRU-64", "Linear QR")
FAMILIES = ("A", "B")
PRICES = (0.2, 0.5, 1.0)


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _seed_dir(root: Path, seed: int) -> Path:
    directory = root / f"seed_{seed}"
    directory.mkdir()
    family_rows = []
    macro_rows = []
    for method_index, method in enumerate(METHODS):
        for price in PRICES:
            selected = []
            for family_index, family in enumerate(FAMILIES):
                active = method_index + family_index * 0.1 + price + (seed - 42) * 0.01
                plus = max(active, 0.0)
                row = {
                    "dataset_family": family,
                    "method": method,
                    "alarm_price": price,
                    "selected_alpha": 0.01,
                    "selected_jdr": active + 0.01,
                    "selected_fpr": 0.01,
                    "active_NDU": active,
                    "NDU_plus": plus,
                    "covered_streams": 2,
                }
                family_rows.append(row)
                selected.append(row)
            for metric in ("active_NDU", "NDU_plus"):
                macro_rows.append(
                    {
                        "method": method,
                        "metric": metric,
                        "alarm_price": price,
                        "utility": np.mean([row[metric] for row in selected]),
                        "covered_families": len(FAMILIES),
                    }
                )
    _write_csv(directory / "by_family.csv", family_rows)
    _write_csv(directory / "macro_summary.csv", macro_rows)
    _write_csv(
        directory / "family_curves.csv",
        [
            {
                "dataset_family": "A",
                "method": "PACE",
                "alpha": 0.01,
                "jdr_at_3": 0.1,
                "fpr_n": 0.01,
                "covered_streams": 2,
            }
        ],
    )
    (directory / "coverage.json").write_text(
        json.dumps(
            {
                "expected_streams": 4,
                "expected_families": list(FAMILIES),
                "pace_present": 4,
                "baseline_present": 4,
                "missing_pace": [],
                "missing_baseline": [],
            }
        ),
        encoding="utf-8",
    )
    (directory / "RUN.json").write_text(
        json.dumps(
            {
                "manifest_aggregate_sha256": "test-manifest",
                "n_streams": 4,
                "pace_seed": seed,
                "control_seed": seed,
                "n_invalid_scores": 0,
            }
        ),
        encoding="utf-8",
    )
    return directory


def test_aggregate_writes_requested_schemas_and_population_sd(tmp_path: Path) -> None:
    seed_dirs = {seed: _seed_dir(tmp_path, seed) for seed in (42, 43, 44)}
    output = tmp_path / "out"

    aggregate_seed_results(
        seed_dirs=seed_dirs,
        output=output,
        expected_manifest_hash="test-manifest",
        expected_families=FAMILIES,
        expected_streams=4,
    )

    with (output / "family_values.csv").open(encoding="utf-8") as handle:
        family_rows = list(csv.DictReader(handle))
    assert list(family_rows[0]) == [
        "method",
        "seed",
        "lambda",
        "metric",
        "family",
        "value",
    ]
    assert len(family_rows) == 108

    with (output / "macro_summary.csv").open(encoding="utf-8") as handle:
        macro_rows = list(csv.DictReader(handle))
    assert list(macro_rows[0]) == [
        "method",
        "seed",
        "lambda",
        "active_NDU",
        "NDU_plus",
    ]
    assert len(macro_rows) == 27

    with (output / "three_seed_summary.csv").open(encoding="utf-8") as handle:
        summary = list(csv.DictReader(handle))
    assert len(summary) == 18
    first = summary[0]
    assert list(first) == [
        "method",
        "lambda",
        "metric",
        "mean",
        "population_std",
    ]
    assert float(first["population_std"]) == pytest.approx(
        np.std([0.0, 0.01, 0.02]), abs=1e-12
    )


def test_aggregate_rejects_incomplete_family_coverage(tmp_path: Path) -> None:
    seed_dirs = {seed: _seed_dir(tmp_path, seed) for seed in (42, 43, 44)}
    rows = list(csv.DictReader((seed_dirs[44] / "by_family.csv").open(encoding="utf-8")))
    _write_csv(seed_dirs[44] / "by_family.csv", rows[:-1])

    with pytest.raises(ValueError, match="family rows"):
        aggregate_seed_results(
            seed_dirs=seed_dirs,
            output=tmp_path / "out",
            expected_manifest_hash="test-manifest",
            expected_families=FAMILIES,
            expected_streams=4,
        )
