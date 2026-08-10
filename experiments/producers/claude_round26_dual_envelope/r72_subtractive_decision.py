# -*- coding: utf-8 -*-
"""Run the unchanged formal evaluator and apply the locked subtraction gate."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
PRIMARY_PRICE = 0.5


def primary_pause_decision(
    incumbent: dict[int, float],
    variant: dict[int, float],
) -> dict:
    """Pause iff the unrounded three-seed primary mean strictly improves."""
    if set(incumbent) != set(SEEDS) or set(variant) != set(SEEDS):
        raise ValueError("pause gate requires exactly seeds 42, 43, and 44")
    incumbent_values = np.asarray([incumbent[seed] for seed in SEEDS], dtype=float)
    variant_values = np.asarray([variant[seed] for seed in SEEDS], dtype=float)
    deltas = variant_values - incumbent_values
    incumbent_mean = float(incumbent_values.mean())
    variant_mean = float(variant_values.mean())
    return {
        "primary_alarm_price": PRIMARY_PRICE,
        "incumbent_by_seed": {str(seed): float(incumbent[seed]) for seed in SEEDS},
        "variant_by_seed": {str(seed): float(variant[seed]) for seed in SEEDS},
        "paired_delta_by_seed": {
            str(seed): float(deltas[index]) for index, seed in enumerate(SEEDS)
        },
        "incumbent_mean": incumbent_mean,
        "variant_mean": variant_mean,
        "variant_population_sd": float(variant_values.std(ddof=0)),
        "paired_delta_mean": float(deltas.mean()),
        "paired_delta_population_sd": float(deltas.std(ddof=0)),
        "pause": bool(variant_mean > incumbent_mean),
    }


def load_primary_values(macro_csv: Path) -> dict[int, float]:
    """Load unrounded PACE active NDU at the locked primary price."""
    values: dict[int, float] = {}
    with Path(macro_csv).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("method") != "PACE":
                continue
            if float(row["alarm_price"]) != PRIMARY_PRICE:
                continue
            values[int(row["pace_seed"])] = float(row["active_ndu"])
    if set(values) != set(SEEDS):
        raise ValueError(f"primary rows missing or extra: {sorted(values)}")
    return values


def run_formal_variant_benchmark(seed_dirs: dict[int, Path], out_dir: Path) -> None:
    """Redirect only PACE score stores and call the unchanged r60 evaluator."""
    if set(seed_dirs) != set(SEEDS):
        raise ValueError("formal benchmark requires exactly seeds 42/43/44")
    import r60_deterministic_benchmark as benchmark

    benchmark.PACE_SEED_DIRS = {
        str(seed): Path(seed_dirs[seed]) for seed in SEEDS
    }
    benchmark.run(Path(out_dir))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--incumbent-macro",
        default=str(HERE / "results" / "r69_memory_main_benchmark" / "macro_ndu.csv"),
    )
    parser.add_argument("--seed42", required=True)
    parser.add_argument("--seed43", required=True)
    parser.add_argument("--seed44", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out_dir = Path(args.out)
    run_formal_variant_benchmark(
        {42: Path(args.seed42), 43: Path(args.seed43), 44: Path(args.seed44)},
        out_dir,
    )
    decision = primary_pause_decision(
        load_primary_values(Path(args.incumbent_macro)),
        load_primary_values(out_dir / "macro_ndu.csv"),
    )
    (out_dir / "SUBTRACTIVE_DECISION.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
