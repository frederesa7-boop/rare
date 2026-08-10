from __future__ import annotations

import sys
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from r75_efficiency_scalability import _build_models  # noqa: E402


def test_final_pace_gate_has_two_expert_input():
    pace, _gru, _linear = _build_models()
    assert pace.gate[0].in_features == 128
