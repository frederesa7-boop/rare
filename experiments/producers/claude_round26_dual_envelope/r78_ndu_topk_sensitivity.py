# -*- coding: utf-8 -*-
"""Deterministic NDU@k sensitivity for the frozen memory-only PACE line.

This analysis leaves the registered NDU@3 artifacts untouched.  It changes
only the root-hit mask from ``hit3`` to ``hit1`` or ``hit10`` while preserving
the admitted panel, score stores, alpha grid, trimming, family-first macro,
alarm-price grid, and fixed baseline channels used by r69/r60.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import r60_deterministic_benchmark as R60


HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "results" / "r78_ndu_topk_sensitivity"
SUPPORTED_K = (1, 10)
PRIMARY_LAMBDA = 0.5


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_curves(diagnosis_k: int):
    if diagnosis_k not in SUPPORTED_K:
        raise ValueError(f"unsupported diagnosis k={diagnosis_k}")

    imports = R60._runtime_imports()
    load_stream = imports["load_stream"]
    conformal = imports["conformal"]
    r49 = imports["r49"]
    apply_overrides = imports["apply_overrides"]
    min_seed = int(imports["MIN_SEED"])
    event_ids = imports["event_ids"]
    nan_trim = imports["nan_trim"]

    manifest, entries = R60._load_manifest()
    expected = {entry["stream_id"] for entry in entries}
    baseline_scores = r49.micro_scores_conv(True)
    curves = defaultdict(lambda: R60.CurveAccumulator(len(R60.ALPHAS)))
    coverage = defaultdict(set)
    invalid_scores: list[dict] = []
    hit_key = f"hit{diagnosis_k}"
    started = time.time()

    for number, entry in enumerate(entries, 1):
        stream_id = entry["stream_id"]
        stream0 = load_stream(R60.TIMELINE / f"{stream_id}.npz")
        if stream0 is None:
            raise ValueError(f"timeline loader rejected {stream_id}")
        meta = stream0["meta"]
        if meta["dataset_family"] != entry["dataset_family"]:
            raise ValueError(f"family mismatch for {stream_id}")
        stream = apply_overrides(stream0)
        if hit_key not in stream:
            raise ValueError(f"{stream_id} has no {hit_key}")

        family = meta["dataset_family"]
        a, b = int(meta["a"]), int(meta["b"])
        length = len(stream0["ratio_score"])
        if length != int(entry["T"]):
            raise ValueError(f"T mismatch for {stream_id}")
        evaluation_mask = np.arange(length) >= b
        event_mask = np.asarray(stream["E"], dtype=bool)
        normal_mask = np.asarray(stream["N"], dtype=bool)
        hit = np.asarray(stream[hit_key], dtype=bool)

        for seed in R60.PACE_SEED_DIRS:
            raw = R60._load_pace_score(seed, stream_id, length)
            score = nan_trim(raw, a, b)
            calibration = score[a:b][np.isfinite(score[a:b])]
            if len(calibration) < min_seed:
                _event_ids, n_events = event_ids(event_mask & evaluation_mask)
                curves[(seed, family, "PACE")].add_no_fire(
                    stream_id,
                    event_mask,
                    normal_mask,
                    evaluation_mask,
                    n_events,
                )
                invalid_scores.append(
                    {
                        "diagnosis_k": diagnosis_k,
                        "training_seed": seed,
                        "dataset_family": family,
                        "stream_id": stream_id,
                        "finite_calibration_values": len(calibration),
                        "handling": "invalid_score_no_fire",
                    }
                )
            else:
                curves[(seed, family, "PACE")].add(
                    stream_id,
                    score,
                    calibration,
                    event_mask,
                    normal_mask,
                    hit,
                    evaluation_mask,
                    conformal,
                    event_ids,
                )
            coverage[(seed, "PACE")].add(stream_id)

        channels = r49.chans_for(meta, stream_id, length, b, baseline_scores, True)
        missing = set(R60.BASELINES) - set(channels)
        if missing:
            raise ValueError(f"baseline channels missing for {stream_id}: {sorted(missing)}")
        for method in R60.BASELINES:
            score, calibration = channels[method]
            curves[("fixed", family, method)].add(
                stream_id,
                score,
                calibration,
                event_mask,
                normal_mask,
                hit,
                evaluation_mask,
                conformal,
                event_ids,
            )
            coverage[("fixed", method)].add(stream_id)

        if number % 500 == 0 or number == len(entries):
            print(
                f"[r78 k={diagnosis_k}] {number}/{len(entries)} "
                f"{time.time() - started:.0f}s",
                flush=True,
            )

    for seed in R60.PACE_SEED_DIRS:
        R60.assert_exact_coverage(expected, coverage[(seed, "PACE")], f"PACE seed {seed}")
    for method in R60.BASELINES:
        R60.assert_exact_coverage(expected, coverage[("fixed", method)], method)
    return curves, manifest, entries, invalid_scores


def _curve_for(curves, seed: str, family: str, method: str):
    key = (seed, family, method) if method == "PACE" else ("fixed", family, method)
    return curves[key]


def summarize_k(diagnosis_k: int, curves):
    macro_rows: list[dict] = []
    family_rows: list[dict] = []
    macro_lookup: dict[tuple[str, str, float], float] = {}
    family_lookup: dict[tuple[str, str, str, float], float] = {}

    for seed in R60.PACE_SEED_DIRS:
        for alarm_price in R60.LAMBDAS:
            values_by_method = {}
            for method in R60.METHODS:
                per_family = []
                for family in R60.FAMILIES:
                    arrays = _curve_for(curves, seed, family, method).arrays()
                    active = R60.family_ndu(
                        arrays["jdr"], arrays["fpr"], alarm_price, False
                    )
                    per_family.append(active)
                    family_lookup[(seed, family, method, alarm_price)] = active
                    family_rows.append(
                        {
                            "diagnosis_k": diagnosis_k,
                            "pace_seed": seed,
                            "dataset_family": family,
                            "method": method,
                            "alarm_price": alarm_price,
                            "active_ndu": format(active, ".12g"),
                        }
                    )
                values_by_method[method] = float(np.mean(per_family))
                macro_lookup[(seed, method, alarm_price)] = values_by_method[method]

            for method in R60.METHODS:
                macro_rows.append(
                    {
                        "diagnosis_k": diagnosis_k,
                        "pace_seed": seed,
                        "method": method,
                        "alarm_price": alarm_price,
                        "active_ndu": format(values_by_method[method], ".12g"),
                        "rank_active": 1
                        + sum(
                            value > values_by_method[method]
                            for value in values_by_method.values()
                        ),
                    }
                )

    slice_rows: list[dict] = []
    for alarm_price in R60.LAMBDA_SLICES:
        pace_values = np.asarray(
            [macro_lookup[(seed, "PACE", alarm_price)] for seed in R60.PACE_SEED_DIRS],
            dtype=np.float64,
        )
        baseline_values = {
            method: macro_lookup[("42", method, alarm_price)]
            for method in R60.BASELINES
        }
        best_method = max(baseline_values, key=baseline_values.get)
        best_value = baseline_values[best_method]
        slice_rows.append(
            {
                "diagnosis_k": diagnosis_k,
                "alarm_price": alarm_price,
                "pace_mean": format(float(pace_values.mean()), ".12g"),
                "pace_std": format(float(pace_values.std()), ".12g"),
                "pace_min": format(float(pace_values.min()), ".12g"),
                "pace_max": format(float(pace_values.max()), ".12g"),
                "best_baseline": best_method,
                "best_baseline_value": format(best_value, ".12g"),
                "pace_mean_margin": format(float(pace_values.mean() - best_value), ".12g"),
                "pace_seeds_above_best_baseline": int((pace_values > best_value).sum()),
            }
        )

    family_comparison: list[dict] = []
    for family in R60.FAMILIES:
        pace_values = np.asarray(
            [
                family_lookup[(seed, family, "PACE", PRIMARY_LAMBDA)]
                for seed in R60.PACE_SEED_DIRS
            ],
            dtype=np.float64,
        )
        baselines = {
            method: family_lookup[("42", family, method, PRIMARY_LAMBDA)]
            for method in R60.BASELINES
        }
        best_method = max(baselines, key=baselines.get)
        best_value = baselines[best_method]
        family_comparison.append(
            {
                "diagnosis_k": diagnosis_k,
                "alarm_price": PRIMARY_LAMBDA,
                "dataset_family": family,
                "pace_mean": format(float(pace_values.mean()), ".12g"),
                "pace_std": format(float(pace_values.std()), ".12g"),
                "best_baseline": best_method,
                "best_baseline_value": format(best_value, ".12g"),
                "pace_mean_margin": format(float(pace_values.mean() - best_value), ".12g"),
                "pace_seeds_above_best_baseline": int((pace_values > best_value).sum()),
            }
        )
    return macro_rows, family_rows, slice_rows, family_comparison


def run(output_dir: Path, ks: tuple[int, ...]) -> None:
    started = time.time()
    R60.PACE_SEED_DIRS = {
        "42": HERE / "results" / "twobranch_s42_nolocal",
        "43": HERE / "results" / "twobranch_s43_nolocal",
        "44": HERE / "results" / "twobranch_s44_nolocal",
    }
    all_macro: list[dict] = []
    all_family: list[dict] = []
    all_slices: list[dict] = []
    all_family_comparison: list[dict] = []
    invalid_rows: list[dict] = []
    manifest_hash = None
    admitted_streams = None

    for diagnosis_k in ks:
        curves, manifest, entries, invalid = build_curves(diagnosis_k)
        macro, family, slices, family_comparison = summarize_k(diagnosis_k, curves)
        all_macro.extend(macro)
        all_family.extend(family)
        all_slices.extend(slices)
        all_family_comparison.extend(family_comparison)
        invalid_rows.extend(invalid)
        manifest_hash = manifest["aggregate_sha256"]
        admitted_streams = len(entries)

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "macro": output_dir / "macro_ndu_topk.csv",
        "per_family": output_dir / "per_family_ndu_topk.csv",
        "slices": output_dir / "summary_slices.csv",
        "family_primary": output_dir / "family_comparison_lambda_0p5.csv",
        "invalid": output_dir / "invalid_score_no_fire.csv",
    }
    _write_csv(outputs["macro"], all_macro)
    _write_csv(outputs["per_family"], all_family)
    _write_csv(outputs["slices"], all_slices)
    _write_csv(outputs["family_primary"], all_family_comparison)
    if invalid_rows:
        _write_csv(outputs["invalid"], invalid_rows)
    else:
        outputs["invalid"].write_text(
            "diagnosis_k,training_seed,dataset_family,stream_id,"
            "finite_calibration_values,handling\n",
            encoding="utf-8",
        )

    record = {
        "schema_version": "pace-ndu-topk-sensitivity-v1",
        "diagnosis_k": list(ks),
        "primary_ndu_at_3_unchanged": True,
        "pace_score_dirs": {
            seed: str(path.resolve()) for seed, path in R60.PACE_SEED_DIRS.items()
        },
        "manifest_aggregate_sha256": manifest_hash,
        "admitted_streams": admitted_streams,
        "families": list(R60.FAMILIES),
        "alphas": list(R60.ALPHAS),
        "alarm_prices": list(R60.LAMBDAS),
        "invalid_score_no_fire_rows": len(invalid_rows),
        "elapsed_seconds": round(time.time() - started, 3),
        "outputs": {
            name: {"path": str(path.resolve()), "sha256": _sha256(path)}
            for name, path in outputs.items()
        },
    }
    (output_dir / "RUN.json").write_text(
        json.dumps(record, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"[R78-DONE] {record['elapsed_seconds']}s -> {output_dir}", flush=True)


def parse_ks(raw: str) -> tuple[int, ...]:
    values = tuple(int(token.strip()) for token in raw.split(",") if token.strip())
    if not values or any(value not in SUPPORTED_K for value in values):
        raise ValueError(f"--ks must be a non-empty subset of {SUPPORTED_K}")
    if len(set(values)) != len(values):
        raise ValueError("--ks contains duplicates")
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ks", default="1,10")
    arguments = parser.parse_args()
    run(arguments.output_dir, parse_ks(arguments.ks))
