from .base import FamilySpec

SPEC = FamilySpec(
    name="LEMMA",
    mode="continuous",
    replay_units=4,
    rankers=("n-sigma",),
    evidence_unit="per-KPI/SLO residual",
    threshold_reference=(217, 217),
    timestamp_basis="unix-utc",
    availability="unknown",
)
