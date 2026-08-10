"""Four fixed detector baselines in the current paper."""

from .bocpd import SPEC as BOCPD
from .d3r import SPEC as D3R
from .mtgflow import SPEC as MTGFLOW
from .tranad import SPEC as TRANAD


BASELINE_SPECS = {
    spec.method: spec
    for spec in (TRANAD, BOCPD, MTGFLOW, D3R)
}
