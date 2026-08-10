"""D3R interoperability metadata; no D3R implementation is vendored."""

from .base import BaselineSpec

SPEC = BaselineSpec(
    method="Domain-D3R",
    upstream_name="D3R",
    licence="unknown-no-redistribution",
    redistributable=False,
    implementation="external-adapter-only",
)
