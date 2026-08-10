"""MTGFlow frozen-score adapter metadata (upstream code remains MIT)."""

from .base import BaselineSpec

SPEC = BaselineSpec(
    method="Domain-MTGFlow",
    upstream_name="MTGFlow",
    licence="MIT",
    redistributable=True,
    implementation="optional-external-wrapper",
)
