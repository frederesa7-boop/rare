"""Main Experiment 05: Operational Profile and CPU Runtime Microbenchmark.

Covers Main Manuscript Table 2, Figure 9, and Supplementary Table S12.
Verifies the frozen protocol configuration (24 nominal alpha levels, 512-step
Local FIFO, 64-step query, 7 geometric history scales 64..16,384) and—when
PyTorch is available—verifies the exact 102,342-parameter Historical Context
MQ encoder and executes a single-threaded CPU timing sanity check.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from experiments._archive_io import emit_report  # noqa: E402
from rare.memory import MEMORY_HORIZON, PAPER_MEMORY_PAIRS, QUERY_LENGTH, REFRESH_STRIDE  # noqa: E402


def run(run_timing: bool = False) -> dict:
    cfg = json.loads((REPO_ROOT / "configs" / "protocol_freeze.json").read_text(encoding="utf-8"))
    alphas = cfg.get("alphas", [])
    assert len(alphas) == 24, f"Expected 24 frozen alpha levels, got {len(alphas)}"
    assert QUERY_LENGTH == 64 and REFRESH_STRIDE == 64 and MEMORY_HORIZON == 16384
    assert len(PAPER_MEMORY_PAIRS) == 8  # 1 compatibility row + 7 geometric history scales

    summary = {
        "frozen_alpha_grid_size": len(alphas),
        "query_length": QUERY_LENGTH,
        "refresh_stride": REFRESH_STRIDE,
        "memory_horizon": MEMORY_HORIZON,
        "history_scales": 7,
        "published_cpu_ms_per_step_C16_64_256": [1.81, 3.81, 12.10],
    }

    if importlib.util.find_spec("torch") is not None:
        import torch
        from rare.encoder import HistoricalContextMQEncoder, inference_parameter_count

        model = HistoricalContextMQEncoder(seed=42, route="MQ", device="cpu")
        model.eval()
        n_params = inference_parameter_count(model)
        assert n_params == 102_342, f"Expected 102,342 params, got {n_params}"
        summary["verified_mq_parameters"] = n_params

        if run_timing:
            torch.set_num_threads(1)
            recent = torch.randn(16, 64)
            tokens = torch.randn(16, 8, 10)
            with torch.no_grad():
                for _ in range(4):
                    _ = model(recent, tokens)
                t0 = time.perf_counter()
                for _ in range(16):
                    _ = model(recent, tokens)
                dt = (time.perf_counter() - t0) * 1000.0 / 16.0
            summary["local_sanity_ms_per_step_C16"] = round(dt, 2)
    else:
        summary["verified_mq_parameters"] = "skipped (PyTorch not installed)"

    return {
        "experiment_id": "main_05_runtime_benchmark",
        "suite": "main",
        "title": "Frozen operational profile and 102,342-param encoder check (Table 2, Fig 9, Table S12)",
        "status": "PASS",
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-timing", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    emit_report(run(run_timing=args.run_timing), args.json)


if __name__ == "__main__":
    main()
