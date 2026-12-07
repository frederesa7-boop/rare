"""RARE: Reliability-aware ranking exposure for online root-cause analysis.

Core NumPy/SciPy modules (``memory``, ``features``, ``diagnostics``, ``gates``,
``agreement``, ``metrics``) have no PyTorch dependency. The Historical Context
neural encoder (``encoder``, ``training``) requires PyTorch when imported.
"""

from __future__ import annotations

from .agreement import (
    TEN_VOTE_RULES,
    AgreementResult,
    combine_branch_votes,
    native_scalar_score,
    rare_agreement_actions,
    replay_ten_rules,
    trimmed_calibration,
)
from .gates import (
    AdaptiveConformalGate,
    CusumGate,
    FixedQuantileGate,
    GateStep,
    GateTrace,
    GridGateTrace,
    RollingQuantileGate,
    replay_gate,
    replay_gate_grid,
    split_conformal_actions,
    sprt_actions,
    upper_order_statistic,
)
from .metrics import (
    display_precision,
    evaluate_action_matrix,
    exact_wilcoxon_signed_rank,
    holm_bonferroni_adjust,
    matched_fpr_interpolate,
    select_lofo_transfer,
    select_operating_index,
    select_own_envelope,
    two_cost_utility,
)

__all__ = [
    "TEN_VOTE_RULES",
    "AgreementResult",
    "AdaptiveConformalGate",
    "CusumGate",
    "FixedQuantileGate",
    "GateStep",
    "GateTrace",
    "GridGateTrace",
    "RollingQuantileGate",
    "combine_branch_votes",
    "display_precision",
    "evaluate_action_matrix",
    "exact_wilcoxon_signed_rank",
    "holm_bonferroni_adjust",
    "matched_fpr_interpolate",
    "native_scalar_score",
    "rare_agreement_actions",
    "replay_gate",
    "replay_gate_grid",
    "replay_ten_rules",
    "select_lofo_transfer",
    "select_operating_index",
    "select_own_envelope",
    "split_conformal_actions",
    "sprt_actions",
    "trimmed_calibration",
    "two_cost_utility",
    "upper_order_statistic",
]
