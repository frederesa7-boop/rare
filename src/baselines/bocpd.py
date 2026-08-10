"""BARO-BOCPD frozen statistical score adapter metadata."""

from .base import BaselineSpec

SPEC = BaselineSpec(
    method="Domain-BOCPD",
    upstream_name="BARO-BOCPD",
    licence="source-terms-apply",
    redistributable=False,
    implementation="score-import-and-statistical-adapter",
)
