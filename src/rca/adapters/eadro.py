from .base import FamilySpec

SPEC = FamilySpec(
    name="Eadro",
    mode="continuous",
    replay_units=2,
    rankers=("BARO", "n-sigma"),
    evidence_unit="per-service residual",
    threshold_reference=(900, 900),
    availability="public-source-data-terms-apply",
)
