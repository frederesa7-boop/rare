"""Fail-closed import of round-9 continuous and round-22 case score exports."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


BASELINE_METHODS = (
    "TSAD-TranAD",
    "Domain-BOCPD",
    "Domain-MTGFlow",
    "Domain-D3R",
)
MIN_CALIBRATION = 8


class ScoreContractError(ValueError):
    """Raised when a frozen detector export violates the paper contract."""


def right_edge_windows(
    telemetry: np.ndarray,
    window: int,
    *,
    start: int | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield causal windows whose right endpoint is the retained score time."""

    telemetry = np.asarray(telemetry)
    if telemetry.ndim != 2 or int(window) < 1:
        raise ValueError("telemetry must be 2-D and window positive")
    first = int(window) - 1 if start is None else max(int(start), int(window) - 1)
    for time_index in range(first, len(telemetry)):
        yield time_index, telemetry[time_index - int(window) + 1 : time_index + 1].copy()


def trim_calibration(values, min_size: int = MIN_CALIBRATION) -> np.ndarray:
    """Apply the common finite and ``median + 8 IQR`` self-cleaning rule."""

    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if len(finite) < int(min_size):
        raise ScoreContractError("calibration has too few finite values")
    median = np.median(finite)
    q75, q25 = np.percentile(finite, [75, 25])
    iqr = max(float(q75 - q25), 1e-9)
    trimmed = finite[finite <= median + 8.0 * iqr]
    if len(trimmed) < int(min_size):
        raise ScoreContractError("calibration trim left too few values")
    return trimmed


@dataclass(frozen=True)
class FrozenScoreChannel:
    method: str
    stream_id: str
    score: np.ndarray
    calibration: np.ndarray
    fit_end: int
    calibration_end: int
    source_sha256: str
    case_id: str = ""
    causal_right_edge: bool = True
    case_state_reset: bool = False

    def __post_init__(self) -> None:
        if self.method not in BASELINE_METHODS:
            raise ScoreContractError(f"unknown current-paper method: {self.method}")
        score = np.asarray(self.score, dtype=np.float64).copy()
        calibration = np.asarray(self.calibration, dtype=np.float64).copy()
        if score.ndim != 1 or not 0 < self.fit_end < self.calibration_end <= len(score):
            raise ScoreContractError("score split boundaries are invalid")
        if np.any(np.isfinite(score[: self.calibration_end])):
            raise ScoreContractError("retained detector scores must begin at the test boundary")
        if len(calibration) < MIN_CALIBRATION or not np.isfinite(calibration).all():
            raise ScoreContractError("calibration contract is invalid")
        if len(self.source_sha256) != 64:
            raise ScoreContractError("source sha256 is invalid")
        score.setflags(write=False)
        calibration.setflags(write=False)
        object.__setattr__(self, "score", score)
        object.__setattr__(self, "calibration", calibration)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_method(method: str) -> None:
    if method not in BASELINE_METHODS:
        raise ScoreContractError(f"method is outside the current paper: {method}")


def import_continuous_score(
    path: str | Path,
    method: str,
    stream_id: str,
    *,
    total: int,
    fit_end: int,
    calibration_end: int,
) -> FrozenScoreChannel:
    """Import ``score_cal`` and test-only ``score_te`` from a continuous shard."""

    _validate_method(method)
    path = Path(path)
    with np.load(path, allow_pickle=False) as source:
        if not {"score_cal", "score_te"}.issubset(source.files):
            raise ScoreContractError("continuous score shard is missing arrays")
        score_test = np.asarray(source["score_te"], dtype=np.float64)
        calibration = trim_calibration(source["score_cal"])
    if score_test.shape != (int(total) - int(calibration_end),):
        raise ScoreContractError("test score length mismatch")
    score = np.full(int(total), np.nan, dtype=np.float64)
    score[int(calibration_end) :] = score_test
    return FrozenScoreChannel(
        method=method,
        stream_id=stream_id,
        score=score,
        calibration=calibration,
        fit_end=int(fit_end),
        calibration_end=int(calibration_end),
        source_sha256=_sha256(path),
    )


def import_case_score_shard(
    path: str | Path,
    method: str,
    *,
    timeline_splits: dict[str, tuple[int, int, int]],
) -> dict[str, FrozenScoreChannel]:
    """Split a safe, concatenated case shard and reset state for every case."""

    _validate_method(method)
    path = Path(path)
    with np.load(path, allow_pickle=False) as source:
        required = {
            "score_cal",
            "score_te",
            "case_keys",
            "case_offsets",
            "case_lengths",
            "stream_map_json",
        }
        if not required.issubset(source.files):
            raise ScoreContractError("case score shard is missing arrays")
        calibration = trim_calibration(source["score_cal"])
        score_test = np.asarray(source["score_te"], dtype=np.float64)
        case_keys = np.asarray(source["case_keys"]).astype(str)
        offsets = np.asarray(source["case_offsets"], dtype=np.int64)
        lengths = np.asarray(source["case_lengths"], dtype=np.int64)
        mapping = json.loads(str(source["stream_map_json"]))
    if len(case_keys) != len(offsets) or len(offsets) != len(lengths):
        raise ScoreContractError("case index lengths do not match")
    if len(set(case_keys)) != len(case_keys):
        raise ScoreContractError("duplicate case key")
    occupied = np.zeros(len(score_test), dtype=bool)
    output: dict[str, FrozenScoreChannel] = {}
    digest = _sha256(path)
    for case_key, offset, length in zip(case_keys, offsets, lengths):
        start, stop = int(offset), int(offset + length)
        if start < 0 or stop > len(score_test) or np.any(occupied[start:stop]):
            raise ScoreContractError("case offsets overlap or leave the shard")
        occupied[start:stop] = True
        for stream_id in mapping.get(str(case_key), []):
            if stream_id not in timeline_splits:
                raise ScoreContractError(f"missing timeline split for {stream_id}")
            fit_end, calibration_end, total = timeline_splits[stream_id]
            if total - calibration_end != int(length):
                raise ScoreContractError(f"test score length mismatch for {stream_id}")
            score = np.full(total, np.nan, dtype=np.float64)
            score[calibration_end:] = score_test[start:stop]
            output[stream_id] = FrozenScoreChannel(
                method=method,
                stream_id=stream_id,
                score=score,
                calibration=calibration.copy(),
                fit_end=fit_end,
                calibration_end=calibration_end,
                source_sha256=digest,
                case_id=str(case_key),
                case_state_reset=True,
            )
    return output
