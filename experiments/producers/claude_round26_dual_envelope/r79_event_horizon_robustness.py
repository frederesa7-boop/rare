"""Fixed-horizon event robustness for the final PACE operating curves."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class HorizonAccumulator:
    """Sufficient statistics for one family/method/seed horizon curve."""

    alphas: tuple[float, ...]
    horizons: tuple[int, ...]
    stream_ids: set[str] = field(default_factory=set)
    fpr_sum: np.ndarray = field(init=False)
    diagnosed_events: dict[int, np.ndarray] = field(init=False)
    delay_sum: dict[int, np.ndarray] = field(init=False)
    total_events: int = 0

    def __post_init__(self) -> None:
        if not self.alphas or not self.horizons:
            raise ValueError("alphas and horizons must be non-empty")
        if any(int(horizon) <= 0 for horizon in self.horizons):
            raise ValueError("horizons must be positive")
        if len(set(self.horizons)) != len(self.horizons):
            raise ValueError("horizons must be unique")
        n_alpha = len(self.alphas)
        self.fpr_sum = np.zeros(n_alpha, dtype=np.float64)
        self.diagnosed_events = {
            int(horizon): np.zeros(n_alpha, dtype=np.int64)
            for horizon in self.horizons
        }
        self.delay_sum = {
            int(horizon): np.zeros(n_alpha, dtype=np.int64)
            for horizon in self.horizons
        }

    def _claim_stream(self, stream_id: str) -> None:
        if stream_id in self.stream_ids:
            raise ValueError(f"duplicate stream in accumulator: {stream_id}")
        self.stream_ids.add(stream_id)

    def add(
        self,
        stream_id: str,
        score: np.ndarray,
        calibration: np.ndarray,
        event_mask: np.ndarray,
        normal_mask: np.ndarray,
        hit3: np.ndarray,
        evaluation_mask: np.ndarray,
        conformal,
        event_ids,
    ) -> None:
        self._claim_stream(stream_id)
        score = np.asarray(score, dtype=np.float64)
        calibration = np.asarray(calibration, dtype=np.float64)
        event_mask = np.asarray(event_mask, dtype=bool)
        normal_mask = np.asarray(normal_mask, dtype=bool)
        hit3 = np.asarray(hit3, dtype=bool)
        evaluation_mask = np.asarray(evaluation_mask, dtype=bool)
        if not (
            score.shape
            == event_mask.shape
            == normal_mask.shape
            == hit3.shape
            == evaluation_mask.shape
        ):
            raise ValueError("stream score and masks must be shape-matched")
        event_mask = event_mask & evaluation_mask
        normal_mask = normal_mask & evaluation_mask
        n_normal = int(normal_mask.sum())
        if int(event_mask.sum()) == 0 or n_normal == 0:
            raise ValueError(f"ineligible replay unit reached evaluator: {stream_id}")
        ids, n_events = event_ids(event_mask)
        ids = np.asarray(ids, dtype=int)
        if ids.shape != score.shape or int(n_events) <= 0:
            raise ValueError(f"invalid event labelling for {stream_id}")
        self.total_events += int(n_events)
        finite = np.isfinite(score)

        for index, alpha in enumerate(self.alphas):
            threshold = conformal(calibration, alpha)
            fire = finite & (score > threshold) & evaluation_mask
            self.fpr_sum[index] += float((fire & normal_mask).sum()) / n_normal
            offsets = first_correct_offsets(ids, fire & event_mask & hit3)
            if len(offsets) != int(n_events):
                raise ValueError(f"event-count mismatch for {stream_id}")
            for horizon in self.horizons:
                horizon = int(horizon)
                self.diagnosed_events[horizon][index] += sum(
                    offset is not None and offset < horizon
                    for offset in offsets.values()
                )
                self.delay_sum[horizon][index] += sum(
                    restricted_delays(offsets, horizon)
                )

    def add_no_fire(
        self,
        stream_id: str,
        event_mask: np.ndarray,
        normal_mask: np.ndarray,
        evaluation_mask: np.ndarray,
        n_events: int,
    ) -> None:
        self._claim_stream(stream_id)
        event_mask = np.asarray(event_mask, dtype=bool)
        normal_mask = np.asarray(normal_mask, dtype=bool)
        evaluation_mask = np.asarray(evaluation_mask, dtype=bool)
        if not (event_mask.shape == normal_mask.shape == evaluation_mask.shape):
            raise ValueError("stream masks must be shape-matched")
        if (
            int((event_mask & evaluation_mask).sum()) == 0
            or int((normal_mask & evaluation_mask).sum()) == 0
            or int(n_events) <= 0
        ):
            raise ValueError(f"ineligible replay unit reached evaluator: {stream_id}")
        self.total_events += int(n_events)
        for horizon in self.horizons:
            self.delay_sum[int(horizon)] += int(horizon) * int(n_events)

    def arrays(self, horizon: int) -> dict[str, np.ndarray]:
        horizon = int(horizon)
        if horizon not in self.diagnosed_events:
            raise ValueError(f"unknown horizon: {horizon}")
        if not self.stream_ids or self.total_events <= 0:
            raise ValueError("empty horizon accumulator")
        return {
            "fpr": self.fpr_sum / len(self.stream_ids),
            "edr": self.diagnosed_events[horizon] / self.total_events,
            "restricted_delay": self.delay_sum[horizon] / self.total_events,
        }


def _validated_event_inputs(
    event_ids: np.ndarray, correct_fire: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    event_ids = np.asarray(event_ids, dtype=int)
    correct_fire = np.asarray(correct_fire, dtype=bool)
    if event_ids.ndim != 1 or correct_fire.ndim != 1:
        raise ValueError("event IDs and correct-fire mask must be one-dimensional")
    if event_ids.shape != correct_fire.shape:
        raise ValueError("event IDs and correct-fire mask must be shape-matched")
    return event_ids, correct_fire


def first_correct_offsets(
    event_ids: np.ndarray, correct_fire: np.ndarray
) -> dict[int, int | None]:
    """Return the first root-correct exposure offset for each nonnegative event."""
    event_ids, correct_fire = _validated_event_inputs(event_ids, correct_fire)
    offsets: dict[int, int | None] = {}
    for event in np.unique(event_ids[event_ids >= 0]):
        positions = np.flatnonzero(event_ids == int(event))
        hits = np.flatnonzero(correct_fire[positions])
        offsets[int(event)] = int(hits[0]) if hits.size else None
    return offsets


def fixed_horizon_event_outcomes(
    event_ids: np.ndarray, correct_fire: np.ndarray, horizon: int
) -> dict[int, bool]:
    """Mark events diagnosed by a root-correct exposure before ``horizon``."""
    if int(horizon) <= 0:
        raise ValueError("horizon must be positive")
    return {
        event: offset is not None and offset < int(horizon)
        for event, offset in first_correct_offsets(event_ids, correct_fire).items()
    }


def restricted_delays(
    first_offsets: Mapping[int, int | None], horizon: int
) -> list[int]:
    """Censor missing or post-horizon first exposures at ``horizon``."""
    if int(horizon) <= 0:
        raise ValueError("horizon must be positive")
    return [
        int(offset) if offset is not None and offset < int(horizon) else int(horizon)
        for offset in first_offsets.values()
    ]


def family_first_from_active_values(active_values: np.ndarray) -> float:
    """Apply the no-fire floor per family before macro averaging."""
    active_values = np.asarray(active_values, dtype=np.float64)
    if active_values.ndim != 1 or active_values.size == 0:
        raise ValueError("family active utilities must be a non-empty vector")
    if not np.isfinite(active_values).all():
        raise ValueError("family active utilities must be finite")
    return float(np.maximum(active_values, 0.0).mean())


def select_horizon_policy(
    edr: np.ndarray,
    fpr: np.ndarray,
    restricted_delay: np.ndarray,
    alarm_price: float,
) -> dict[str, float | int]:
    """Select the active alpha, then report its no-fire-clipped utility."""
    edr = np.asarray(edr, dtype=np.float64)
    fpr = np.asarray(fpr, dtype=np.float64)
    restricted_delay = np.asarray(restricted_delay, dtype=np.float64)
    if edr.ndim != 1 or edr.size == 0:
        raise ValueError("event-diagnosis curve must be a non-empty vector")
    if edr.shape != fpr.shape or edr.shape != restricted_delay.shape:
        raise ValueError("EDR, FPR, and delay curves must be shape-matched")
    if not (
        np.isfinite(edr).all()
        and np.isfinite(fpr).all()
        and np.isfinite(restricted_delay).all()
        and np.isfinite(float(alarm_price))
    ):
        raise ValueError("policy-selection inputs must be finite")
    utilities = np.round(edr - float(alarm_price) * fpr, 12)
    index = int(np.argmax(utilities))
    active = round(float(utilities[index]), 12)
    return {
        "active_utility": active,
        "ndu_plus": max(active, 0.0),
        "coverage": float(edr[index]),
        "restricted_delay": float(restricted_delay[index]),
        "index": index,
    }


def summarize_horizon_curves(
    curves: Mapping,
    labels: tuple[tuple[str, str], ...],
    families: tuple[str, ...],
    alphas: tuple[float, ...],
    horizons: tuple[int, ...],
    alarm_prices: tuple[float, ...],
) -> tuple[list[dict], list[dict]]:
    """Select family policies and compute family-first macro summaries."""
    by_family: list[dict] = []
    macro: list[dict] = []
    for seed, method in labels:
        for horizon in horizons:
            for alarm_price in alarm_prices:
                selected_rows = []
                for family in families:
                    curve = curves[(seed, family, method)]
                    arrays = (
                        curve.arrays(horizon)
                        if isinstance(curve, HorizonAccumulator)
                        else curve[int(horizon)]
                    )
                    selected = select_horizon_policy(
                        arrays["edr"],
                        arrays["fpr"],
                        arrays["restricted_delay"],
                        alarm_price,
                    )
                    row = {
                        "training_seed": str(seed),
                        "dataset_family": family,
                        "method": method,
                        "horizon": int(horizon),
                        "alarm_price": float(alarm_price),
                        "selected_alpha": float(alphas[int(selected["index"])]),
                        "active_utility": float(selected["active_utility"]),
                        "ndu_plus": float(selected["ndu_plus"]),
                        "selected_coverage": float(selected["coverage"]),
                        "selected_restricted_delay": float(
                            selected["restricted_delay"]
                        ),
                    }
                    by_family.append(row)
                    selected_rows.append(row)
                macro.append(
                    {
                        "training_seed": str(seed),
                        "method": method,
                        "horizon": int(horizon),
                        "alarm_price": float(alarm_price),
                        "active_utility": round(
                            float(np.mean([x["active_utility"] for x in selected_rows])),
                            12,
                        ),
                        "hedu_plus": round(
                            float(np.mean([x["ndu_plus"] for x in selected_rows])),
                            12,
                        ),
                        "selected_coverage": round(
                            float(
                                np.mean([x["selected_coverage"] for x in selected_rows])
                            ),
                            12,
                        ),
                        "selected_restricted_delay": round(
                            float(
                                np.mean(
                                    [
                                        x["selected_restricted_delay"]
                                        for x in selected_rows
                                    ]
                                )
                            ),
                            12,
                        ),
                        "n_families": len(families),
                    }
                )
    return by_family, macro


HORIZONS = (5, 10, 20)
REPORT_PRICES = (0.5, 1.0)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty result table: {path}")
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


def build_complete_horizon_curves():
    """Replay the exact audited panel under all horizon/alpha combinations."""
    import r60_deterministic_benchmark as r60

    here = Path(__file__).resolve().parent
    r60.PACE_SEED_DIRS = {
        "42": here / "results" / "twobranch_s42_nolocal",
        "43": here / "results" / "twobranch_s43_nolocal",
        "44": here / "results" / "twobranch_s44_nolocal",
    }
    imports = r60._runtime_imports()
    load_stream = imports["load_stream"]
    conformal = imports["conformal"]
    r49 = imports["r49"]
    apply_overrides = imports["apply_overrides"]
    event_ids = imports["event_ids"]
    nan_trim = imports["nan_trim"]
    min_seed = int(imports["MIN_SEED"])

    manifest, entries = r60._load_manifest()
    expected_by_family = {
        family: {
            entry["stream_id"]
            for entry in entries
            if entry["dataset_family"] == family
        }
        for family in r60.FAMILIES
    }
    baseline_scores = r49.micro_scores_conv(True)
    curves: dict[tuple[str, str, str], HorizonAccumulator] = defaultdict(
        lambda: HorizonAccumulator(tuple(r60.ALPHAS), HORIZONS)
    )
    invalid_scores: list[dict] = []
    started = time.time()

    for number, entry in enumerate(entries, 1):
        stream_id = entry["stream_id"]
        stream0 = load_stream(r60.TIMELINE / f"{stream_id}.npz")
        if stream0 is None:
            raise ValueError(f"timeline loader rejected admitted stream {stream_id}")
        meta = stream0["meta"]
        family = meta["dataset_family"]
        if family != entry["dataset_family"]:
            raise ValueError(f"family mismatch for {stream_id}")
        stream = apply_overrides(stream0)
        a, b = int(meta["a"]), int(meta["b"])
        length = len(stream0["ratio_score"])
        if length != int(entry["T"]):
            raise ValueError(f"T mismatch for {stream_id}")
        evaluation_mask = np.arange(length) >= b
        event_mask = np.asarray(stream["E"], dtype=bool)
        normal_mask = np.asarray(stream["N"], dtype=bool)
        hit3 = np.asarray(stream["hit3"], dtype=bool)

        for seed in r60.PACE_SEED_DIRS:
            accumulator = curves[(seed, family, "PACE")]
            raw = r60._load_pace_score(seed, stream_id, length)
            score = nan_trim(raw, a, b)
            calibration = score[a:b][np.isfinite(score[a:b])]
            if len(calibration) < min_seed:
                _ids, n_events = event_ids(event_mask & evaluation_mask)
                accumulator.add_no_fire(
                    stream_id,
                    event_mask,
                    normal_mask,
                    evaluation_mask,
                    n_events,
                )
                invalid_scores.append(
                    {
                        "training_seed": seed,
                        "dataset_family": family,
                        "stream_id": stream_id,
                        "finite_calibration_values": len(calibration),
                        "handling": "invalid_score_no_fire",
                    }
                )
            else:
                accumulator.add(
                    stream_id,
                    score,
                    calibration,
                    event_mask,
                    normal_mask,
                    hit3,
                    evaluation_mask,
                    conformal,
                    event_ids,
                )

        channels = r49.chans_for(
            meta, stream_id, length, b, baseline_scores, True
        )
        missing = set(r60.BASELINES) - set(channels)
        if missing:
            raise ValueError(
                f"baseline channels missing for {stream_id}: {sorted(missing)}"
            )
        for method in r60.BASELINES:
            score, calibration = channels[method]
            curves[("fixed", family, method)].add(
                stream_id,
                score,
                calibration,
                event_mask,
                normal_mask,
                hit3,
                evaluation_mask,
                conformal,
                event_ids,
            )

        if number % 250 == 0 or number == len(entries):
            print(
                f"[r79] complete horizon curves {number}/{len(entries)} "
                f"{time.time() - started:.0f}s",
                flush=True,
            )

    labels = tuple((seed, "PACE") for seed in r60.PACE_SEED_DIRS) + tuple(
        ("fixed", method) for method in r60.BASELINES
    )
    for seed, method in labels:
        for family in r60.FAMILIES:
            r60.assert_exact_coverage(
                expected_by_family[family],
                curves[(seed, family, method)].stream_ids,
                f"{method} seed {seed} family {family}",
            )
    return curves, manifest, entries, invalid_scores, labels, r60


def run(out_dir: Path) -> dict:
    curves, manifest, entries, invalid_scores, labels, r60 = (
        build_complete_horizon_curves()
    )
    by_family, macro = summarize_horizon_curves(
        curves,
        labels,
        tuple(r60.FAMILIES),
        tuple(r60.ALPHAS),
        HORIZONS,
        tuple(r60.LAMBDAS),
    )
    for row in by_family:
        row["n_streams"] = len(
            curves[
                (row["training_seed"], row["dataset_family"], row["method"])
            ].stream_ids
        )
        row["n_events"] = curves[
            (row["training_seed"], row["dataset_family"], row["method"])
        ].total_events

    out_dir.mkdir(parents=True, exist_ok=True)
    by_family_path = out_dir / "by_family.csv"
    macro_path = out_dir / "macro_summary.csv"
    invalid_path = out_dir / "invalid_scores.csv"
    _write_csv(by_family_path, by_family)
    _write_csv(macro_path, macro)
    if invalid_scores:
        _write_csv(invalid_path, invalid_scores)
    elif invalid_path.exists():
        invalid_path.unlink()

    run_record = {
        "experiment": "M4 fixed-horizon event robustness",
        "estimand": "EDR_H@3 - lambda * FPR_N, family-first alpha selection",
        "horizons": list(HORIZONS),
        "restricted_delay_report_prices": list(REPORT_PRICES),
        "alphas": list(r60.ALPHAS),
        "alarm_prices": list(r60.LAMBDAS),
        "pace_training_seeds": list(r60.PACE_SEED_DIRS),
        "baselines": list(r60.BASELINES),
        "families": list(r60.FAMILIES),
        "n_streams": len(entries),
        "manifest_aggregate_sha256": manifest["aggregate_sha256"],
        "invalid_score_handling": "safe no-fire with denominators retained",
        "n_invalid_pace_scores": len(invalid_scores),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "result_sha256": {
            "by_family.csv": _sha256(by_family_path),
            "macro_summary.csv": _sha256(macro_path),
        },
    }
    (out_dir / "RUN.json").write_text(
        json.dumps(run_record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return run_record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent
        / "results"
        / "r79_event_horizon_robustness",
    )
    args = parser.parse_args()
    record = run(args.out)
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
