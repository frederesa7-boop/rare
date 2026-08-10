from .base import FamilySpec

SPEC = FamilySpec(
    name="GAIA",
    mode="continuous",
    replay_units=3,
    rankers=("BARO", "GVAR", "n-sigma"),
    evidence_unit="per-service residual",
    threshold_reference=(900, 900),
    timestamp_basis="audited-local-to-utc",
    label_time_offset_seconds=-8 * 3600,
    availability="public-source-data-terms-apply",
)
