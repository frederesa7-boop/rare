"""Shared audited family-adapter contract."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FamilySpec:
    name: str
    mode: str
    replay_units: int
    rankers: tuple[str, ...]
    evidence_unit: str
    threshold_reference: tuple[int, int]
    timestamp_basis: str = "audited-native"
    label_time_offset_seconds: int = 0
    reset_at_case_boundary: bool = False
    availability: str = "restricted"

    def __post_init__(self) -> None:
        if self.mode not in {"continuous", "case"}:
            raise ValueError("mode must be continuous or case")
        if self.mode == "case" and not self.reset_at_case_boundary:
            raise ValueError("case adapters must reset state at every case boundary")
        low, high = self.threshold_reference
        if not (0 < low <= high):
            raise ValueError("invalid threshold-reference range")

    def correct_label_timestamps(self, timestamps: np.ndarray) -> np.ndarray:
        """Apply the audited label-only timestamp correction, never score-dependent."""

        return np.asarray(timestamps, dtype=np.int64) + int(self.label_time_offset_seconds)


def validate_case_ids(spec: FamilySpec, case_ids: np.ndarray) -> None:
    case_ids = np.asarray(case_ids, dtype=object)
    if spec.mode == "case" and any(not str(value) for value in case_ids):
        raise ValueError(f"{spec.name} requires a non-empty case id for every row")
