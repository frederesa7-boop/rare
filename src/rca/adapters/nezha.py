from .base import FamilySpec

SPEC = FamilySpec(
    name="Nezha",
    mode="case",
    replay_units=200,
    rankers=("BARO", "n-sigma"),
    evidence_unit="per-service residual",
    threshold_reference=(29, 29),
    timestamp_basis="unix-utc",
    reset_at_case_boundary=True,
    availability="unknown",
)
