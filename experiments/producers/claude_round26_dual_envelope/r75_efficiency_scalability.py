"""CPU efficiency and channel-scalability benchmark for envelope models."""
from __future__ import annotations

import csv
import json
import os
import platform
import time
from pathlib import Path

import numpy as np


def timing_summary(seconds: list[float]) -> float:
    if not seconds:
        raise ValueError("at least one timing sample is required")
    return round(1000.0 * float(np.median(seconds)), 6)


def _time_call(function, warmup: int = 20, repeats: int = 100) -> float:
    for _ in range(warmup):
        function()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return timing_summary(samples)


def _parameter_count(parameters) -> int:
    return int(sum(parameter.numel() for parameter in parameters))


def _cpu_name() -> str:
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _build_models():
    # Import the final remote A3-E definition first. The historical GRU script
    # imports an older module with the same top-level name, so reversing this
    # order would bind SubtractiveA3EModel to the obsolete three-expert gate.
    from r70_subtractive_core import SubtractiveA3EModel
    from r52_gru_quantile import QuantModel

    pace = SubtractiveA3EModel(64, 42, 1e-3, "strict7")
    gru = QuantModel("gru64", 42)
    linear = QuantModel("linqr", 42)
    return pace, gru, linear


def run() -> tuple[Path, Path]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    here = Path(__file__).resolve().parent

    import torch
    import torch.nn.functional as functional

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    from r70_subtractive_core import (
        _standardize,
        build_anchor,
        build_subtractive_tokens,
    )

    pace, gru, linear = _build_models()
    for optimizer_owner in (pace, gru, linear):
        optimizer_owner.opt = None

    pace_modules = (
        pace.embed_l,
        pace.enc_l,
        pace.embed_m,
        pace.xattn,
        pace.gate,
        pace.head,
    )
    pace_parameters = [pace.pos_l]
    for module in pace_modules:
        pace_parameters.extend(module.parameters())
        module.eval()
    gru.gru.eval()
    gru.head.eval()
    linear.lin.eval()
    parameter_counts = {
        "PACE": _parameter_count(pace_parameters),
        "GRU-64": _parameter_count(
            list(gru.gru.parameters()) + list(gru.head.parameters())
        ),
        "Linear QR": _parameter_count(linear.lin.parameters()),
    }

    rng = np.random.default_rng(20260723)
    rows = []
    history_length = 16_384
    for channels in (16, 64, 256):
        y = rng.standard_normal((history_length, channels)).astype(np.float32)
        anchor, scale = build_anchor(y, history_length)
        tokens = build_subtractive_tokens(y, history_length, "strict7")
        recent, standardized_tokens = _standardize(
            y[-64:].T, tokens, anchor, scale
        )
        recent = np.asarray(recent, dtype=np.float32)
        standardized_tokens = np.asarray(standardized_tokens.transpose(1, 0, 2), dtype=np.float32)

        def pace_forward():
            with torch.no_grad():
                rz = torch.as_tensor(recent, dtype=torch.float32, device=pace.dev)
                tok = torch.as_tensor(
                    standardized_tokens, dtype=torch.float32, device=pace.dev
                )
                hidden, *_ = pace._experts(rz, tok)
                functional.softplus(pace.head(hidden)[:, 0])

        def gru_forward():
            gru.predict(recent)

        def linear_forward():
            linear.predict(recent)

        def pace_refresh():
            m, s = build_anchor(y, history_length)
            token = build_subtractive_tokens(y, history_length, "strict7")
            _standardize(y[-64:].T, token, m, s)

        def simple_refresh():
            m, s = build_anchor(y, history_length)
            np.nan_to_num((y[-64:].T - m[:, None]) / s[:, None], nan=0.0)

        model_times = {
            "PACE": _time_call(pace_forward),
            "GRU-64": _time_call(gru_forward),
            "Linear QR": _time_call(linear_forward),
        }
        refresh_times = {
            "PACE": _time_call(pace_refresh, warmup=2, repeats=9) / 64.0,
            "GRU-64": _time_call(simple_refresh, warmup=2, repeats=15) / 64.0,
            "Linear QR": _time_call(simple_refresh, warmup=2, repeats=15) / 64.0,
        }
        for method in ("PACE", "GRU-64", "Linear QR"):
            total = model_times[method] + refresh_times[method]
            rows.append(
                {
                    "method": method,
                    "parameters": parameter_counts[method],
                    "parameter_memory_mb_fp32": round(
                        parameter_counts[method] * 4 / (1024**2), 6
                    ),
                    "channels": channels,
                    "model_forward_ms": round(model_times[method], 6),
                    "amortized_feature_refresh_ms": round(refresh_times[method], 6),
                    "amortized_total_ms_per_step": round(total, 6),
                    "steps_per_second": round(1000.0 / total, 3),
                }
            )
        print(
            f"[r75] channels={channels} "
            + " ".join(
                f"{method}={model_times[method]+refresh_times[method]:.3f}ms"
                for method in ("PACE", "GRU-64", "Linear QR")
            ),
            flush=True,
        )

    out = here / "results"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "r75_efficiency_scalability.csv"
    environment_path = out / "r75_efficiency_environment.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    environment = {
        "cpu": _cpu_name(),
        "device": "CPU",
        "torch_threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "history_length": history_length,
        "memory_refresh_stride": 64,
        "warmup_iterations": 20,
        "timed_iterations": 100,
        "statistic": "median wall-clock latency",
        "weights": "random architecture-equivalent weights",
    }
    environment_path.write_text(
        json.dumps(environment, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[r75-done] rows={len(rows)} cpu={environment['cpu']}")
    return csv_path, environment_path


if __name__ == "__main__":
    run()
