"""Versioned, label-separated schema for time-indexed RCA evidence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class EvidenceError(ValueError):
    """Raised when evidence violates alignment, causality, or label boundaries."""


def _readonly(array: np.ndarray) -> np.ndarray:
    result = np.asarray(array).copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class EvidenceStream:
    stream_id: str
    family: str
    case_id: str
    timestamps: np.ndarray
    evidence: np.ndarray
    variable_names: tuple[str, ...]
    fit_end: int
    calibration_end: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        timestamps = np.asarray(self.timestamps)
        evidence = np.asarray(self.evidence, dtype=np.float64)
        if not self.stream_id or not self.family:
            raise EvidenceError("stream_id and family are required")
        if timestamps.ndim != 1 or len(timestamps) != len(evidence):
            raise EvidenceError("timestamps/evidence length mismatch")
        if len(timestamps) > 1 and not np.all(timestamps[1:] > timestamps[:-1]):
            raise EvidenceError("timestamps must be strictly increasing")
        if evidence.ndim != 2 or evidence.shape[1] != len(self.variable_names):
            raise EvidenceError("evidence/variable_names shape mismatch")
        if len(set(self.variable_names)) != len(self.variable_names):
            raise EvidenceError("variable names must be unique")
        if not 0 < int(self.fit_end) < int(self.calibration_end) <= len(evidence):
            raise EvidenceError("require 0 < fit_end < calibration_end <= T")
        if any(key.lower() in {"event", "normal", "roots", "labels"} for key in self.metadata):
            raise EvidenceError("retrospective labels cannot be embedded in causal metadata")
        object.__setattr__(self, "timestamps", _readonly(timestamps))
        object.__setattr__(self, "evidence", _readonly(evidence))
        object.__setattr__(self, "variable_names", tuple(map(str, self.variable_names)))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def topk_order(self) -> np.ndarray:
        sortable = np.where(np.isfinite(self.evidence), self.evidence, -np.inf)
        order = np.argsort(-sortable, axis=1, kind="stable")
        return _readonly(order.astype(np.int32))

    @property
    def sha256(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.stream_id.encode())
        digest.update(self.family.encode())
        digest.update(self.case_id.encode())
        digest.update(np.ascontiguousarray(self.timestamps).tobytes())
        digest.update(np.ascontiguousarray(self.evidence).tobytes())
        digest.update(json.dumps(self.variable_names).encode())
        digest.update(str(self.fit_end).encode())
        digest.update(str(self.calibration_end).encode())
        return digest.hexdigest()


@dataclass(frozen=True)
class RetrospectiveLabels:
    event: np.ndarray
    normal: np.ndarray
    roots: np.ndarray

    def __post_init__(self) -> None:
        event = np.asarray(self.event, dtype=bool)
        normal = np.asarray(self.normal, dtype=bool)
        roots = np.asarray(self.roots, dtype=bool)
        if event.ndim != 1 or normal.shape != event.shape:
            raise EvidenceError("event/normal label shape mismatch")
        if roots.ndim != 2 or roots.shape[0] != len(event):
            raise EvidenceError("root-label shape mismatch")
        if np.any(event & normal):
            raise EvidenceError("event and normal masks overlap")
        object.__setattr__(self, "event", _readonly(event))
        object.__setattr__(self, "normal", _readonly(normal))
        object.__setattr__(self, "roots", _readonly(roots))


@dataclass(frozen=True)
class FrozenReplay:
    stream_id: str
    family: str
    case_id: str
    timestamps: np.ndarray
    topk_order: np.ndarray
    fire: np.ndarray
    evidence_sha256: str
    variable_count: int
    labels: RetrospectiveLabels | None = None

    @property
    def topk_masks(self) -> dict[int, np.ndarray]:
        if self.labels is None:
            raise EvidenceError("labels have not been joined")
        result: dict[int, np.ndarray] = {}
        for k in (1, 3, 5, 10):
            width = min(k, self.variable_count)
            chosen = self.topk_order[:, :width]
            result[k] = np.take_along_axis(self.labels.roots, chosen, axis=1).any(axis=1)
        return result


def freeze_actions(stream: EvidenceStream, fire: np.ndarray) -> FrozenReplay:
    """Freeze the action sequence before evaluation labels may be attached."""

    if not isinstance(stream, EvidenceStream):
        raise EvidenceError("actions can be frozen only from an EvidenceStream")
    fire = np.asarray(fire, dtype=bool)
    if fire.shape != (len(stream.timestamps),):
        raise EvidenceError("fire shape mismatch")
    return FrozenReplay(
        stream_id=stream.stream_id,
        family=stream.family,
        case_id=stream.case_id,
        timestamps=_readonly(stream.timestamps),
        topk_order=_readonly(stream.topk_order),
        fire=_readonly(fire),
        evidence_sha256=stream.sha256,
        variable_count=stream.evidence.shape[1],
    )


def join_retrospective_labels(
    replay: FrozenReplay,
    labels: RetrospectiveLabels,
) -> FrozenReplay:
    """Join evaluation-only labels after evidence, ranking, and actions are frozen."""

    if not isinstance(replay, FrozenReplay):
        raise EvidenceError("labels can be joined only after actions are frozen")
    if not isinstance(labels, RetrospectiveLabels):
        raise EvidenceError("retrospective labels are required")
    if labels.event.shape != replay.fire.shape or labels.roots.shape[1] != replay.variable_count:
        raise EvidenceError("labels do not align with the frozen replay")
    return FrozenReplay(**{**replay.__dict__, "labels": labels})
