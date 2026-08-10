from .base import FamilySpec

SPEC = FamilySpec(
    name="DejaVu",
    mode="case",
    replay_units=556,
    rankers=("BARO", "n-sigma"),
    evidence_unit="per-service residual",
    threshold_reference=(29, 29),
    reset_at_case_boundary=True,
    availability="public-source-data-terms-apply",
)
