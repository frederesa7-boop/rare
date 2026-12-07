#!/usr/bin/env python3
"""Single-threaded CPU latency & memory microbenchmark for the RARE exposure layer.

Mirrors the Table 2 / Figure 9 / Table S12 protocol on synthetic ranker evidence
streams (128 warmup steps, 5 timed repetitions across C in {16, 64, 256} channels)
using the frozen 102,342-parameter Historical Context MQ encoder and 512-step
Local Adaptive FIFO buffer. Requires PyTorch (`pip install torch`).

Usage:
    python -B -X utf8 scripts/benchmark_runtime.py
"""

from __future__ import annotations

import argparse
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from rare.gates import FixedQuantileGate, RollingQuantileGate  # noqa: E402
from rare.memory import (  # noqa: E402
    QUERY_LENGTH,
    REFRESH_STRIDE,
    build_anchor,
    build_memory_tokens,
    standardize_recent_and_tokens,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", type=int, nargs="+", default=[16, 64, 256])
    parser.add_argument("--warmup", type=int, default=128)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    try:
        import torch
        from rare.encoder import HistoricalContextMQEncoder, inference_parameter_count
    except ImportError as exc:
        raise SystemExit(
            "PyTorch is required for scripts/benchmark_runtime.py (pip install torch)."
        ) from exc

    torch.set_num_threads(1)
    model = HistoricalContextMQEncoder(seed=42, route="MQ", device="cpu")
    model.eval()
    params = inference_parameter_count(model)
    print(f"RARE HistoricalContextMQEncoder (FP32, CPU 1-thread): {params:,} parameters")
    assert params == 102_342, f"Unexpected parameter count: {params}"

    rng = np.random.default_rng(42)
    total_len = 1024 + args.warmup + args.steps
    print(f"{'Channels':>10} {'Mean ms/step':>14} {'SD ms/step':>12} {'Throughput (steps/s)':>22} {'Py Peak MB':>12}")
    for c in args.channels:
        y = rng.normal(size=(total_len, c)).astype(np.float64)
        cal = rng.normal(size=512).astype(np.float64)
        g_gate = FixedQuantileGate(cal, alpha=0.0525)
        h_gate = FixedQuantileGate(cal, alpha=0.0525)
        l_gate = RollingQuantileGate(cal, alpha=0.0525, window=512)

        def run_segment(start_t: int, n_steps: int) -> None:
            anchor = build_anchor(y, start_t)
            memory = build_memory_tokens(y, start_t, layout="paper")
            for offset in range(n_steps):
                t = start_t + offset
                if offset % REFRESH_STRIDE == 0:
                    anchor = build_anchor(y, t)
                    memory = build_memory_tokens(y, t, layout="paper")
                median, scale = anchor
                recent_win = y[t - QUERY_LENGTH : t].T
                recent_std, tok_std = standardize_recent_and_tokens(recent_win, memory, median, scale)
                with torch.no_grad():
                    rt = torch.as_tensor(recent_std, dtype=torch.float32)
                    tt = torch.as_tensor(tok_std.transpose(1, 0, 2), dtype=torch.float32)
                    q_pred = model(rt, tt).numpy()[:, 2]
                upper = median + scale * q_pred
                excess = y[t] - upper
                keep = max(1, int(round(0.25 * c)))
                h_score = float(np.mean(np.sort(excess)[-keep:]))
                n_score = float(np.max(y[t]))
                votes = int(h_gate.step(h_score).fire) + int(g_gate.step(n_score).fire) + int(l_gate.step(n_score).fire)
                _ = votes >= 2

        # Warmup
        run_segment(1024, args.warmup)

        # Timed repetitions
        per_step_ms = []
        peak_mb = 0.0
        for _ in range(args.repeats):
            tracemalloc.start()
            t0 = time.perf_counter()
            run_segment(1024 + args.warmup, args.steps)
            dt = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            per_step_ms.append(1000.0 * dt / args.steps)
            peak_mb = max(peak_mb, peak / (1024 * 1024))

        mean_ms = float(np.mean(per_step_ms))
        sd_ms = float(np.std(per_step_ms, ddof=0))
        tps = 1000.0 / mean_ms
        print(f"{c:>10d} {mean_ms:>14.2f} {sd_ms:>12.2f} {tps:>22.1f} {peak_mb:>12.2f}")


if __name__ == "__main__":
    main()
