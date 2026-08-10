from .base import FamilySpec

SPEC = FamilySpec(
    name="SWaT",
    mode="continuous",
    replay_units=6,
    rankers=("AERCA-style", "CrGSTA", "FEDformer-style", "GVAR-style", "CausalRCA-style", "iTransformer-style"),
    evidence_unit="per-variable innovation/residual",
    threshold_reference=(900, 900),
    availability="restricted",
)
