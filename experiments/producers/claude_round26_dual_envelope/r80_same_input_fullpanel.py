"""Nine-family same-evidence comparison for PACE and learned controls."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from r52_gru_quantile import valid_export


METHODS = ("PACE", "GRU-64", "Linear QR")
REPORT_PRICES = (0.2, 0.5, 1.0)


@dataclass
class SameEvidenceAccumulator:
    n_alpha: int
    stream_ids: set[str] = field(default_factory=set)
    jdr_sum: np.ndarray = field(init=False)
    fpr_sum: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if int(self.n_alpha) <= 0:
            raise ValueError("n_alpha must be positive")
        self.jdr_sum = np.zeros(self.n_alpha, dtype=np.float64)
        self.fpr_sum = np.zeros(self.n_alpha, dtype=np.float64)

    def add(self, stream_id: str, jdr: np.ndarray, fpr: np.ndarray) -> None:
        if stream_id in self.stream_ids:
            raise ValueError(f"duplicate stream in accumulator: {stream_id}")
        jdr = np.asarray(jdr, dtype=np.float64)
        fpr = np.asarray(fpr, dtype=np.float64)
        if jdr.shape != (self.n_alpha,) or fpr.shape != (self.n_alpha,):
            raise ValueError("JDR and FPR must match the declared alpha grid")
        if not (np.isfinite(jdr).all() and np.isfinite(fpr).all()):
            raise ValueError("JDR and FPR curves must be finite")
        self.stream_ids.add(stream_id)
        self.jdr_sum += jdr
        self.fpr_sum += fpr

    def add_no_fire(self, stream_id: str) -> None:
        self.add(stream_id, np.zeros(self.n_alpha), np.zeros(self.n_alpha))

    def arrays(self) -> dict[str, np.ndarray]:
        if not self.stream_ids:
            raise ValueError("empty same-evidence accumulator")
        return {
            "jdr": self.jdr_sum / len(self.stream_ids),
            "fpr": self.fpr_sum / len(self.stream_ids),
        }


def summarize_same_evidence_curves(
    curves,
    methods: tuple[str, ...],
    families: tuple[str, ...],
    alphas: tuple[float, ...],
    alarm_prices: tuple[float, ...],
) -> tuple[list[dict], list[dict]]:
    """Select active family policies, then apply the silence floor by family."""
    by_family = []
    macro = []
    for method in methods:
        for alarm_price in alarm_prices:
            selected_rows = []
            for family in families:
                curve = curves[(family, method)]
                arrays = (
                    curve.arrays()
                    if isinstance(curve, SameEvidenceAccumulator)
                    else curve
                )
                utilities = np.round(
                    np.asarray(arrays["jdr"])
                    - float(alarm_price) * np.asarray(arrays["fpr"]),
                    12,
                )
                index = int(np.argmax(utilities))
                active = float(utilities[index])
                row = {
                    "dataset_family": family,
                    "method": method,
                    "alarm_price": float(alarm_price),
                    "selected_alpha": float(alphas[index]),
                    "selected_jdr": float(arrays["jdr"][index]),
                    "selected_fpr": float(arrays["fpr"][index]),
                    "active_NDU": active,
                    "NDU_plus": max(active, 0.0),
                }
                by_family.append(row)
                selected_rows.append(row)
            for metric in ("active_NDU", "NDU_plus"):
                macro.append(
                    {
                        "method": method,
                        "metric": metric,
                        "alarm_price": float(alarm_price),
                        "utility": round(
                            float(np.mean([row[metric] for row in selected_rows])),
                            12,
                        ),
                        "covered_families": len(families),
                    }
                )
    return by_family, macro


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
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


def _pace_score(
    path: Path, stream_id: str, expected_t: int, expected_seed: int
) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=True) as export:
        if "ratio_notrend" not in export.files:
            raise ValueError(f"ratio_notrend missing from {path}")
        score = np.asarray(export["ratio_notrend"], dtype=np.float64)
        meta = json.loads(str(export["meta_json"]))
    seed = meta.get("training_seed", meta.get("gate_seed"))
    if (
        score.shape != (expected_t,)
        or meta.get("stream_id") != stream_id
        or int(seed) != int(expected_seed)
    ):
        raise ValueError(f"invalid PACE export: {path}")
    return score


def _resolve_baseline(
    directories: tuple[Path, ...],
    stream_id: str,
    expected_t: int,
    expected_seed: int,
) -> Path | None:
    valid = [
        directory / f"{stream_id}__r52.npz"
        for directory in directories
        if valid_export(
            directory / f"{stream_id}__r52.npz",
            stream_id,
            expected_t,
            expected_seed,
        )
    ]
    if len(valid) > 1:
        raise ValueError(f"duplicate valid r52 exports for {stream_id}: {valid}")
    return valid[0] if valid else None


def run(
    output: Path,
    baseline_dirs: tuple[Path, ...],
    pace_dir: Path,
    seed: int = 42,
) -> dict:
    import r60_deterministic_benchmark as r60

    imports = r60._runtime_imports()
    load_stream = imports["load_stream"]
    apply_overrides = imports["apply_overrides"]
    conformal = imports["conformal"]
    nan_trim = imports["nan_trim"]
    min_seed = int(imports["MIN_SEED"])
    manifest, entries = r60._load_manifest()
    expected = {entry["stream_id"] for entry in entries}

    output.mkdir(parents=True, exist_ok=True)
    baseline_paths = {}
    missing_pace = []
    missing_baseline = []
    source_counts = {str(path.resolve()): 0 for path in baseline_dirs}
    for entry in entries:
        stream_id = entry["stream_id"]
        if not (pace_dir / f"{stream_id}__r55.npz").is_file():
            missing_pace.append(stream_id)
        baseline = _resolve_baseline(
            baseline_dirs, stream_id, int(entry["T"]), seed
        )
        if baseline is None:
            missing_baseline.append(stream_id)
        else:
            baseline_paths[stream_id] = baseline
            source_counts[str(baseline.parent.resolve())] += 1
    coverage = {
        "expected_streams": len(expected),
        "expected_families": list(r60.FAMILIES),
        "pace_present": len(expected) - len(missing_pace),
        "baseline_present": len(baseline_paths),
        "missing_pace": missing_pace,
        "missing_baseline": missing_baseline,
        "baseline_source_counts": source_counts,
    }
    (output / "coverage.json").write_text(
        json.dumps(coverage, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if missing_pace or missing_baseline:
        raise ValueError(
            f"same-evidence panel incomplete: missing PACE={len(missing_pace)} "
            f"missing controls={len(missing_baseline)}"
        )

    curves: dict[tuple[str, str], SameEvidenceAccumulator] = defaultdict(
        lambda: SameEvidenceAccumulator(len(r60.ALPHAS))
    )
    invalid_scores = []
    for number, entry in enumerate(entries, 1):
        stream_id = entry["stream_id"]
        stream0 = load_stream(r60.TIMELINE / f"{stream_id}.npz")
        if stream0 is None:
            raise ValueError(f"timeline loader rejected admitted stream {stream_id}")
        meta = stream0["meta"]
        family = meta["dataset_family"]
        stream = apply_overrides(stream0)
        a, b = int(meta["a"]), int(meta["b"])
        length = len(stream0["ratio_score"])
        evaluation = np.arange(length) >= b
        event = np.asarray(stream["E"], dtype=bool) & evaluation
        normal = np.asarray(stream["N"], dtype=bool) & evaluation
        hit3 = np.asarray(stream["hit3"], dtype=bool)
        if not event.any() or not normal.any():
            raise ValueError(f"ineligible admitted stream: {stream_id}")

        with np.load(baseline_paths[stream_id], allow_pickle=True) as baseline:
            sources = {
                "PACE": _pace_score(
                    pace_dir / f"{stream_id}__r55.npz", stream_id, length, seed
                ),
                "GRU-64": np.asarray(baseline["ratio_gru64"], dtype=np.float64),
                "Linear QR": np.asarray(baseline["ratio_linqr"], dtype=np.float64),
            }
        for method, raw in sources.items():
            score = nan_trim(raw, a, b)
            calibration = score[a:b][np.isfinite(score[a:b])]
            accumulator = curves[(family, method)]
            if len(calibration) < min_seed:
                accumulator.add_no_fire(stream_id)
                invalid_scores.append(
                    {
                        "dataset_family": family,
                        "stream_id": stream_id,
                        "method": method,
                        "finite_calibration_values": len(calibration),
                        "handling": "invalid_score_no_fire",
                    }
                )
                continue
            finite = np.isfinite(score)
            jdr = []
            fpr = []
            for alpha in r60.ALPHAS:
                fire = finite & (score > conformal(calibration, alpha)) & evaluation
                jdr.append(float((fire & event & hit3).sum()) / int(event.sum()))
                fpr.append(float((fire & normal).sum()) / int(normal.sum()))
            accumulator.add(stream_id, np.asarray(jdr), np.asarray(fpr))
        if number % 250 == 0 or number == len(entries):
            print(f"[r80] {number}/{len(entries)}", flush=True)

    for family in r60.FAMILIES:
        expected_family = {
            entry["stream_id"]
            for entry in entries
            if entry["dataset_family"] == family
        }
        for method in METHODS:
            r60.assert_exact_coverage(
                expected_family,
                curves[(family, method)].stream_ids,
                f"{method} family {family}",
            )

    by_family, macro = summarize_same_evidence_curves(
        curves,
        METHODS,
        tuple(r60.FAMILIES),
        tuple(r60.ALPHAS),
        REPORT_PRICES,
    )
    for row in by_family:
        row["covered_streams"] = len(
            curves[(row["dataset_family"], row["method"])].stream_ids
        )
    curve_rows = []
    for family in r60.FAMILIES:
        for method in METHODS:
            arrays = curves[(family, method)].arrays()
            for index, alpha in enumerate(r60.ALPHAS):
                curve_rows.append(
                    {
                        "dataset_family": family,
                        "method": method,
                        "alpha": alpha,
                        "jdr_at_3": arrays["jdr"][index],
                        "fpr_n": arrays["fpr"][index],
                        "covered_streams": len(curves[(family, method)].stream_ids),
                    }
                )

    paths = {
        "by_family.csv": output / "by_family.csv",
        "macro_summary.csv": output / "macro_summary.csv",
        "family_curves.csv": output / "family_curves.csv",
    }
    _write_csv(paths["by_family.csv"], by_family)
    _write_csv(paths["macro_summary.csv"], macro)
    _write_csv(paths["family_curves.csv"], curve_rows)
    if invalid_scores:
        _write_csv(output / "invalid_scores.csv", invalid_scores)

    record = {
        "experiment": "M5 nine-family same-evidence comparison",
        "pace_seed": int(seed),
        "control_seed": int(seed),
        "methods": list(METHODS),
        "families": list(r60.FAMILIES),
        "n_streams": len(entries),
        "alarm_prices": list(REPORT_PRICES),
        "manifest_aggregate_sha256": manifest["aggregate_sha256"],
        "n_invalid_scores": len(invalid_scores),
        "invalid_score_handling": "safe no-fire with denominators retained",
        "result_sha256": {name: _sha256(path) for name, path in paths.items()},
    }
    (output / "RUN.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return record


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=here / "results" / "r80_same_input_fullpanel",
    )
    parser.add_argument(
        "--pace-dir",
        type=Path,
        default=here / "results" / "twobranch_s42_nolocal",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baseline-dir", type=Path, action="append", required=True)
    args = parser.parse_args()
    record = run(args.out, tuple(args.baseline_dir), args.pace_dir, args.seed)
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
