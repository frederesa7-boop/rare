"""TranAD frozen-score adapter metadata (upstream code remains BSD-3-Clause)."""

from .base import BaselineSpec

SPEC = BaselineSpec(
    method="TSAD-TranAD",
    upstream_name="TranAD",
    licence="BSD-3-Clause",
    redistributable=True,
    implementation="optional-external-wrapper",
)
