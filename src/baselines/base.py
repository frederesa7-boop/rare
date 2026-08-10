"""Metadata-only detector wrapper contract; no unlicensed model code."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BaselineSpec:
    method: str
    upstream_name: str
    licence: str
    redistributable: bool
    implementation: str
    score_contract: str = "causal-right-edge-frozen-score"
    checkpoint_selection: str = "normal-validation-loss-or-nll"
