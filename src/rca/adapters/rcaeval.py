from .base import FamilySpec

SPEC = FamilySpec(
    name="RCAEval",
    mode="case",
    replay_units=1104,
    rankers=("BARO", "n-sigma"),
    evidence_unit="per-service residual",
    threshold_reference=(53, 314),
    reset_at_case_boundary=True,
    availability="public-source-data-terms-apply",
)
