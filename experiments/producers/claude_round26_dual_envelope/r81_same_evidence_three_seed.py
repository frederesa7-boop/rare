"""Aggregate and audit three-seed M5 same-evidence evaluator outputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
METHODS = ("PACE", "GRU-64", "Linear QR")
FAMILIES = (
    "SWaT",
    "Eadro",
    "GAIA",
    "RCAEval",
    "DejaVu",
    "PetShop",
    "Nezha",
    "WADI",
    "LEMMA",
)
PRICES = (0.2, 0.5, 1.0)
MANIFEST_HASH = "f065ba0c325dbcb184d371c9976699c775bf0bcdaab99330790d2be29f40fda0"
TOLERANCE = 1e-10


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    return rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_state(path: Path) -> dict:
    try:
        root = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        head = subprocess.run(
            ["git", "-C", root, "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", root, "status", "--short"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        return {"available": True, "root": root, "head": head, "status": status}
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"available": False, "detail": str(exc)}


def _reference_comparison(seed_dir: Path, reference_dir: Path | None) -> dict:
    if reference_dir is None:
        return {"performed": False}
    comparisons = {}
    all_exact = True
    max_error = 0.0
    for name in ("by_family.csv", "macro_summary.csv", "family_curves.csv"):
        current = seed_dir / name
        reference = reference_dir / name
        exact = _sha256(current) == _sha256(reference)
        comparisons[name] = {
            "exact_sha256_match": exact,
            "current_sha256": _sha256(current),
            "reference_sha256": _sha256(reference),
        }
        all_exact &= exact
    current_macro = {
        (r["method"], r["metric"], float(r["alarm_price"])): float(r["utility"])
        for r in _read_csv(seed_dir / "macro_summary.csv")
    }
    reference_macro = {
        (r["method"], r["metric"], float(r["alarm_price"])): float(r["utility"])
        for r in _read_csv(reference_dir / "macro_summary.csv")
    }
    if current_macro.keys() != reference_macro.keys():
        raise ValueError("seed-42 reference macro keys differ")
    max_error = max(
        abs(current_macro[key] - reference_macro[key]) for key in current_macro
    )
    return {
        "performed": True,
        "all_csv_hashes_exact": all_exact,
        "max_macro_abs_error": max_error,
        "within_tolerance": max_error <= TOLERANCE,
        "files": comparisons,
    }


def aggregate_seed_results(
    seed_dirs: dict[int, Path],
    output: Path,
    expected_manifest_hash: str = MANIFEST_HASH,
    expected_families: tuple[str, ...] = FAMILIES,
    expected_streams: int = 2012,
    reference_dir: Path | None = None,
    command_lines: list[str] | None = None,
) -> dict:
    if set(seed_dirs) != set(SEEDS):
        raise ValueError(f"seed directories must be exactly {SEEDS}")
    output.mkdir(parents=True, exist_ok=True)
    family_values = []
    macro_rows = []
    invalid_counts = {}
    input_records = {}

    expected_family_keys = {
        (method, price, family)
        for method in METHODS
        for price in PRICES
        for family in expected_families
    }

    for seed in SEEDS:
        directory = Path(seed_dirs[seed])
        run = json.loads((directory / "RUN.json").read_text(encoding="utf-8"))
        coverage = json.loads(
            (directory / "coverage.json").read_text(encoding="utf-8")
        )
        if (
            run.get("manifest_aggregate_sha256") != expected_manifest_hash
            or int(run.get("n_streams", -1)) != int(expected_streams)
            or int(run.get("pace_seed", -1)) != seed
            or int(run.get("control_seed", -1)) != seed
        ):
            raise ValueError(f"seed {seed} RUN metadata violates frozen protocol")
        if (
            int(coverage.get("expected_streams", -1)) != int(expected_streams)
            or int(coverage.get("pace_present", -1)) != int(expected_streams)
            or int(coverage.get("baseline_present", -1)) != int(expected_streams)
            or coverage.get("missing_pace")
            or coverage.get("missing_baseline")
            or tuple(coverage.get("expected_families", ())) != tuple(expected_families)
        ):
            raise ValueError(f"seed {seed} coverage violates frozen protocol")

        by_family = _read_csv(directory / "by_family.csv")
        family_keys = {
            (row["method"], float(row["alarm_price"]), row["dataset_family"])
            for row in by_family
        }
        if len(by_family) != len(expected_family_keys) or family_keys != expected_family_keys:
            raise ValueError(f"seed {seed} family rows are incomplete or duplicated")

        grouped_streams: dict[tuple[str, float], int] = defaultdict(int)
        for row in by_family:
            method = row["method"]
            price = float(row["alarm_price"])
            family = row["dataset_family"]
            grouped_streams[(method, price)] += int(row["covered_streams"])
            for metric in ("active_NDU", "NDU_plus"):
                family_values.append(
                    {
                        "method": method,
                        "seed": seed,
                        "lambda": price,
                        "metric": metric,
                        "family": family,
                        "value": format(float(row[metric]), ".12g"),
                    }
                )
        if any(value != expected_streams for value in grouped_streams.values()):
            raise ValueError(f"seed {seed} method/price stream coverage is incomplete")

        frozen_macro = {
            (row["method"], row["metric"], float(row["alarm_price"])): float(
                row["utility"]
            )
            for row in _read_csv(directory / "macro_summary.csv")
        }
        for method in METHODS:
            for price in PRICES:
                selected = [
                    row
                    for row in by_family
                    if row["method"] == method
                    and float(row["alarm_price"]) == price
                ]
                active = float(np.mean([float(row["active_NDU"]) for row in selected]))
                plus = float(np.mean([float(row["NDU_plus"]) for row in selected]))
                for metric, value in (("active_NDU", active), ("NDU_plus", plus)):
                    key = (method, metric, price)
                    if key not in frozen_macro or abs(value - frozen_macro[key]) > TOLERANCE:
                        raise ValueError(f"seed {seed} macro differs from r80 for {key}")
                macro_rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "lambda": price,
                        "active_NDU": format(active, ".12g"),
                        "NDU_plus": format(plus, ".12g"),
                    }
                )

        invalid_counts[str(seed)] = int(run.get("n_invalid_scores", 0))
        input_records[str(seed)] = {
            "directory": str(directory.resolve()),
            "RUN_sha256": _sha256(directory / "RUN.json"),
            "coverage_sha256": _sha256(directory / "coverage.json"),
            "by_family_sha256": _sha256(directory / "by_family.csv"),
            "macro_summary_sha256": _sha256(directory / "macro_summary.csv"),
            "family_curves_sha256": _sha256(directory / "family_curves.csv"),
        }

    three_seed = []
    for method in METHODS:
        for price in PRICES:
            for metric in ("active_NDU", "NDU_plus"):
                values = np.asarray(
                    [
                        float(row[metric])
                        for row in macro_rows
                        if row["method"] == method and float(row["lambda"]) == price
                    ],
                    dtype=np.float64,
                )
                if len(values) != len(SEEDS):
                    raise ValueError(f"missing seed macro for {method}/{price}/{metric}")
                three_seed.append(
                    {
                        "method": method,
                        "lambda": price,
                        "metric": metric,
                        "mean": format(float(values.mean()), ".12g"),
                        "population_std": format(float(values.std(ddof=0)), ".12g"),
                    }
                )

    output_paths = {
        "family_values.csv": output / "family_values.csv",
        "macro_summary.csv": output / "macro_summary.csv",
        "three_seed_summary.csv": output / "three_seed_summary.csv",
    }
    _write_csv(
        output_paths["family_values.csv"],
        ["method", "seed", "lambda", "metric", "family", "value"],
        family_values,
    )
    _write_csv(
        output_paths["macro_summary.csv"],
        ["method", "seed", "lambda", "active_NDU", "NDU_plus"],
        macro_rows,
    )
    _write_csv(
        output_paths["three_seed_summary.csv"],
        ["method", "lambda", "metric", "mean", "population_std"],
        three_seed,
    )

    seed42_comparison = _reference_comparison(seed_dirs[42], reference_dir)
    if seed42_comparison.get("performed") and not (
        seed42_comparison["all_csv_hashes_exact"]
        and seed42_comparison["within_tolerance"]
    ):
        raise ValueError("seed-42 output differs from the frozen reference")

    script_paths = {
        name: HERE / name
        for name in (
            "r52_gru_quantile.py",
            "r60_deterministic_benchmark.py",
            "r80_same_input_fullpanel.py",
            "r81_same_evidence_three_seed.py",
        )
    }
    context_manifest = HERE / "remote_4090" / "context_manifest.json"
    record = {
        "experiment": "M5 three-seed nine-family same-evidence comparison",
        "seeds": list(SEEDS),
        "methods": list(METHODS),
        "families": list(expected_families),
        "n_streams": int(expected_streams),
        "alarm_prices": list(PRICES),
        "metrics": ["active_NDU", "NDU_plus"],
        "manifest_aggregate_sha256": expected_manifest_hash,
        "context_manifest": {
            "path": str(context_manifest.resolve()),
            "file_sha256": _sha256(context_manifest),
        },
        "scripts": {
            name: {"path": str(path.resolve()), "sha256": _sha256(path)}
            for name, path in script_paths.items()
        },
        "commands": list(command_lines or []),
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
            "numpy": np.__version__,
        },
        "repository": _git_state(HERE),
        "per_seed_inputs": input_records,
        "invalid_scores_retained_as_no_fire": invalid_counts,
        "seed_42_reference_comparison": seed42_comparison,
        "outputs": {},
        "deviations": [],
    }
    for name, path in output_paths.items():
        record["outputs"][name] = {
            "path": str(path.resolve()),
            "sha256": _sha256(path),
        }

    manifest_path = output / "RUN_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    audit_lines = [
        "# M5 three-seed same-evidence audit",
        "",
        f"- Manifest: `{expected_manifest_hash}`.",
        f"- Coverage: all {expected_streams} replay units and "
        f"{len(expected_families)} families for every method and seed.",
        "- Seeds: 42/43/44 for PACE, GRU-64, and Linear QR.",
        "- Metrics: active-policy NDU@3 and silence-inclusive NDU+@3.",
        "- Aggregation: operating point selected within family; nine family "
        "values averaged equally.",
        "- Invalid scores: retained as safe no-fire; counts by seed are "
        f"`{invalid_counts}`.",
        "- Protocol deviations: none.",
    ]
    if seed42_comparison.get("performed"):
        audit_lines.extend(
            [
                "- Seed-42 frozen-reference CSV hashes: exact match.",
                "- Seed-42 maximum macro absolute error: "
                f"`{seed42_comparison['max_macro_abs_error']:.3g}`.",
            ]
        )
    audit_path = output / "AUDIT.md"
    audit_path.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
    record["outputs"]["AUDIT.md"] = {
        "path": str(audit_path.resolve()),
        "sha256": _sha256(audit_path),
    }
    manifest_path.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return record


def _seed_assignment(raw: str) -> tuple[int, Path]:
    seed, separator, path = raw.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError("seed directory must be SEED=PATH")
    return int(seed), Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-dir", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--command", action="append", default=[])
    args = parser.parse_args()
    seed_dirs = dict(_seed_assignment(raw) for raw in args.seed_dir)
    record = aggregate_seed_results(
        seed_dirs=seed_dirs,
        output=args.out,
        reference_dir=args.reference_dir,
        command_lines=args.command,
    )
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
