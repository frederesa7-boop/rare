"""Audited nine-family adapter registry."""

from .base import FamilySpec
from .dejavu import SPEC as DEJAVU
from .eadro import SPEC as EADRO
from .gaia import SPEC as GAIA
from .lemma import SPEC as LEMMA
from .nezha import SPEC as NEZHA
from .petshop import SPEC as PETSHOP
from .rcaeval import SPEC as RCAEVAL
from .swat import SPEC as SWAT
from .wadi import SPEC as WADI


FAMILY_SPECS: dict[str, FamilySpec] = {
    spec.name: spec
    for spec in (SWAT, EADRO, GAIA, RCAEVAL, DEJAVU, PETSHOP, NEZHA, WADI, LEMMA)
}


def get_family_spec(name: str) -> FamilySpec:
    try:
        return FAMILY_SPECS[name]
    except KeyError as exc:
        raise ValueError(f"unknown current-paper family: {name}") from exc
