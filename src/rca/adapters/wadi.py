from .base import FamilySpec

SPEC = FamilySpec(
    name="WADI",
    mode="continuous",
    replay_units=1,
    rankers=("n-sigma",),
    evidence_unit="per-signal standardized residual",
    threshold_reference=(900, 900),
    availability="restricted",
)
