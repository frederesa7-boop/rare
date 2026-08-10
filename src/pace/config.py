"""Locked current-paper configuration loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml


EXPECTED_FAMILIES = (
    "SWaT",
    "Eadro",
    "GAIA",
    "RCAEval",
    "DejaVu",
    "PetShop",
    "Nezha",
    "WADI",
    "LEMMA",
)
EXPECTED_EXPERIMENT_IDS = {
    "rq1.ndu3.active",
    "rq1.ndu1.exact_root",
    "rq1.per_family",
    "rq1.regret",
    "rq1.lofo",
    "rq1.aggregation",
    "rq1.pareto",
    "rq2.ndu_plus",
    "rq2.edu_plus",
    "rq3.same_evidence",
    "rq3.ablation.no_gate",
    "rq3.ablation.no_query",
    "rq3.ablation.pooled_history",
    "rq3.efficiency",
}


class ConfigurationError(ValueError):
    """Raised when a paper configuration drifts outside the locked scope."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigurationError(message)


def load_paper_config(path: str | Path) -> dict[str, Any]:
    """Load and fail-closed validate the immutable current-paper protocol."""

    config_path = Path(path)
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    _require(isinstance(data, dict), "paper config must be a mapping")
    _require(tuple(data["panel"]["families"]) == EXPECTED_FAMILIES, "family panel drift")
    _require(data["panel"]["replay_units"] == 2012, "replay-unit count drift")
    _require(data["training"]["seeds"] == [42, 43, 44], "seed scope drift")
    _require(data["metrics"]["primary_top_k"] == 3, "primary metric must be NDU@3")
    _require(data["metrics"]["sensitivity_top_k"] == [1], "only NDU@1 is in scope")
    _require(data["same_evidence"]["seed"] == 42, "same-evidence control is seed 42")
    _require(data["same_evidence"]["replay_units"] == 567, "same-evidence panel drift")
    alpha = np.asarray(data["grids"]["alpha"], dtype=np.float64)
    alarm_price = np.asarray(data["grids"]["lambda"], dtype=np.float64)
    _require(
        alpha.shape == (24,) and np.allclose(alpha, np.geomspace(0.002, 0.30, 24)),
        "alpha grid drift",
    )
    _require(
        alarm_price.shape == (41,) and np.allclose(alarm_price, np.linspace(0.0, 2.0, 41)),
        "lambda grid drift",
    )
    _require(set(data["experiments"]) == EXPECTED_EXPERIMENT_IDS, "experiment scope drift")
    _require(set(data["stages"]) == {"main", "supplement", "all"}, "stage map drift")
    _require(
        data["stages"]["all"]
        == data["stages"]["main"] + data["stages"]["supplement"],
        "all stage must run main then supplement exactly once",
    )
    return data
