# -*- coding: utf-8 -*-
"""Deterministic evaluation on the complete admitted PACE benchmark panel.

This entry point deliberately performs no bootstrap resampling.  It reports
point estimates for the fixed audited panel and keeps training seeds separate.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Set
from dataclasses import dataclass, field
from math import floor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R17 = HERE.parent / "codex_round17_score_to_fire_diagnosis"
R18 = HERE.parent / "codex_round18_online_policies"
R20 = HERE.parent / "codex_round20_envelope_ablation"
TIMELINE = Path(os.environ.get("PACE_TIMELINE_ROOT", R17 / "results" / "timeline"))
MANIFEST = Path(
    os.environ.get("PACE_CONTEXT_MANIFEST", HERE / "remote_4090" / "context_manifest.json")
)
DEFAULT_OUT = HERE / "results" / "r60_deterministic_benchmark"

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
BASELINES = (
    "TSAD-TranAD",
    "Domain-BOCPD",
    "Domain-MTGFlow",
    "Domain-D3R",
)
METHODS = ("PACE",) + BASELINES
PACE_SEED_DIRS = {
    "42": HERE / "results" / "notrend_s42",
    "43": HERE / "remote_4090" / "downloads" / "seed_43",
    "44": HERE / "remote_4090" / "downloads" / "seed_44",
}
ALPHAS = tuple(round(float(x), 10) for x in np.geomspace(0.002, 0.30, 24))
LAMBDAS = tuple(round(float(x), 6) for x in np.linspace(0.0, 2.0, 41))
LAMBDA_SLICES = (0.0, 0.2, 0.5, 1.0, 2.0)
BUDGETS = (0.01, 0.025, 0.05, 0.10)
RQ4_BETA = 0.05
RQ4_VAL_FRAC = 0.67
RQ4_VAL_MIN = 80
RQ4_PACE_VARIANTS = ("core", "core+confirmation")


def family_ndu(
    jdr: np.ndarray,
    fpr: np.ndarray,
    alarm_price: float,
    silence_inclusive: bool = False,
) -> float:
    """Maximise family utility over every predeclared operating point."""
    jdr = np.asarray(jdr, dtype=np.float64)
    fpr = np.asarray(fpr, dtype=np.float64)
    if jdr.shape != fpr.shape or jdr.size == 0:
        raise ValueError("jdr and fpr must be non-empty arrays with equal shape")
    utility = jdr - float(alarm_price) * fpr
    value = float(np.max(utility))
    return max(value, 0.0) if silence_inclusive else value


def capability_at_budget(
    alpha: np.ndarray,
    fpr: np.ndarray,
    jdr: np.ndarray,
    budget: float,
) -> tuple[float, float | None]:
    """Return the best observed JDR at or below a fixed FPR budget."""
    alpha = np.asarray(alpha, dtype=np.float64)
    fpr = np.asarray(fpr, dtype=np.float64)
    jdr = np.asarray(jdr, dtype=np.float64)
    if not (alpha.shape == fpr.shape == jdr.shape):
        raise ValueError("alpha, fpr, and jdr must have equal shape")
    feasible = np.isfinite(fpr) & np.isfinite(jdr) & (fpr <= float(budget))
    if not feasible.any():
        return 0.0, None
    idx = np.flatnonzero(feasible)
    best = int(idx[np.argmax(jdr[idx])])
    return float(jdr[best]), float(alpha[best])


def pareto_mask(fpr: np.ndarray, jdr: np.ndarray) -> np.ndarray:
    """Mark points not dominated by lower/equal FPR and higher/equal JDR."""
    fpr = np.asarray(fpr, dtype=np.float64)
    jdr = np.asarray(jdr, dtype=np.float64)
    if fpr.shape != jdr.shape:
        raise ValueError("fpr and jdr must have equal shape")
    keep = np.isfinite(fpr) & np.isfinite(jdr)
    for i in np.flatnonzero(keep):
        weak = (fpr <= fpr[i]) & (jdr >= jdr[i])
        strict = (fpr < fpr[i]) | (jdr > jdr[i])
        if np.any(keep & weak & strict):
            keep[i] = False
    return keep


def assert_exact_coverage(
    expected: Set[str] | set[str],
    observed: Iterable[str],
    label: str,
) -> None:
    """Fail closed unless a method/seed covers the exact admitted stream set."""
    expected_set = set(expected)
    observed_set = set(observed)
    missing = expected_set - observed_set
    extra = observed_set - expected_set
    if missing or extra:
        raise ValueError(
            f"{label} coverage mismatch: missing={len(missing)} "
            f"extra={len(extra)}"
        )


def rq4_confirmation_mask(variant: str, confirmation: np.ndarray) -> np.ndarray:
    """Return the fixed action mask for the regulated RQ4 core variants."""
    confirmation = np.asarray(confirmation, dtype=bool)
    if variant == "core":
        return np.ones_like(confirmation, dtype=bool)
    if variant == "core+confirmation":
        return confirmation.copy()
    raise ValueError(f"unknown RQ4 PACE variant: {variant}")


def _runtime_imports() -> dict[str, object]:
    for path in (R17, R18, R20, HERE):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from analyze_round17_score_to_fire import load_stream
    from analyze_round18_methods import conformal
    import r49_nduplus as r49
    from confirmation_relock import relock_confirmation
    from r26_eval import apply_overrides, trim_cal
    from r29_edr import MIN_SEED, event_ids
    from r30_deploy import (
        baseline_deploy,
        build_baseline_channels,
        load_micro_pools,
    )
    from r34_unified_full import nan_trim
    from r35_rq4_full import rq4_stats
    from r40_multibeta import alpha_for, regulated_fire

    return {
        "load_stream": load_stream,
        "conformal": conformal,
        "r49": r49,
        "relock_confirmation": relock_confirmation,
        "apply_overrides": apply_overrides,
        "trim_cal": trim_cal,
        "MIN_SEED": MIN_SEED,
        "event_ids": event_ids,
        "baseline_deploy": baseline_deploy,
        "build_baseline_channels": build_baseline_channels,
        "load_micro_pools": load_micro_pools,
        "nan_trim": nan_trim,
        "rq4_stats": rq4_stats,
        "alpha_for": alpha_for,
        "regulated_fire": regulated_fire,
    }


def _load_manifest() -> tuple[dict, list[dict]]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = [x for x in manifest["files"] if x["dataset_family"] in FAMILIES]
    families = {x["dataset_family"] for x in entries}
    if len(entries) != 2012 or families != set(FAMILIES):
        raise ValueError(
            f"admitted manifest must contain 2012 streams across nine families; "
            f"got streams={len(entries)} families={sorted(families)}"
        )
    ids = [x["stream_id"] for x in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate stream_id in admitted context manifest")
    return manifest, sorted(entries, key=lambda x: x["relative_path"])


def _load_pace_score(seed: str, stream_id: str, expected_t: int) -> np.ndarray:
    path = PACE_SEED_DIRS[seed] / f"{stream_id}__r55.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=True) as z:
        if "ratio_notrend" not in z.files:
            raise ValueError(f"ratio_notrend missing from {path}")
        score = np.asarray(z["ratio_notrend"], dtype=np.float64)
        meta = json.loads(str(z["meta_json"])) if "meta_json" in z.files else {}
    if len(score) != expected_t:
        raise ValueError(f"score length mismatch for {path}: {len(score)} != {expected_t}")
    if meta.get("stream_id") != stream_id:
        raise ValueError(f"stream_id mismatch in {path}")
    training_seed = meta.get("training_seed", meta.get("gate_seed"))
    if int(training_seed) != int(seed):
        raise ValueError(f"training seed mismatch in {path}: {training_seed} != {seed}")
    return score


@dataclass
class CurveAccumulator:
    """Complete-panel sufficient statistics for one family/method/seed curve."""

    n_alpha: int
    stream_ids: set[str] = field(default_factory=set)
    jdr_sum: np.ndarray = field(init=False)
    fpr_sum: np.ndarray = field(init=False)
    episodes_per_1k_sum: np.ndarray = field(init=False)
    correct_steps: np.ndarray = field(init=False)
    event_steps: np.ndarray = field(init=False)
    normal_fire_steps: np.ndarray = field(init=False)
    normal_steps: np.ndarray = field(init=False)
    diagnosed_events: np.ndarray = field(init=False)
    total_events: np.ndarray = field(init=False)
    delays: list[list[int]] = field(init=False)

    def __post_init__(self) -> None:
        self.jdr_sum = np.zeros(self.n_alpha, dtype=np.float64)
        self.fpr_sum = np.zeros(self.n_alpha, dtype=np.float64)
        self.episodes_per_1k_sum = np.zeros(self.n_alpha, dtype=np.float64)
        self.correct_steps = np.zeros(self.n_alpha, dtype=np.int64)
        self.event_steps = np.zeros(self.n_alpha, dtype=np.int64)
        self.normal_fire_steps = np.zeros(self.n_alpha, dtype=np.int64)
        self.normal_steps = np.zeros(self.n_alpha, dtype=np.int64)
        self.diagnosed_events = np.zeros(self.n_alpha, dtype=np.int64)
        self.total_events = np.zeros(self.n_alpha, dtype=np.int64)
        self.delays = [[] for _ in range(self.n_alpha)]

    @property
    def n_streams(self) -> int:
        return len(self.stream_ids)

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
        if stream_id in self.stream_ids:
            raise ValueError(f"duplicate stream in accumulator: {stream_id}")
        self.stream_ids.add(stream_id)
        score = np.asarray(score, dtype=np.float64)
        event_mask = np.asarray(event_mask, dtype=bool) & evaluation_mask
        normal_mask = np.asarray(normal_mask, dtype=bool) & evaluation_mask
        hit3 = np.asarray(hit3, dtype=bool)
        n_event_steps = int(event_mask.sum())
        n_normal_steps = int(normal_mask.sum())
        if n_event_steps == 0 or n_normal_steps == 0:
            raise ValueError(f"ineligible replay unit reached evaluator: {stream_id}")
        eid, n_events = event_ids(event_mask)
        finite = np.isfinite(score)
        for index, alpha in enumerate(ALPHAS):
            threshold = conformal(calibration, alpha)
            fire = finite & (score > threshold) & evaluation_mask
            good = fire & event_mask & hit3
            false_steps = fire & normal_mask
            starts = false_steps & ~np.r_[False, false_steps[:-1]]
            diagnosed = np.unique(eid[good]) if good.any() else np.empty(0, dtype=int)

            self.jdr_sum[index] += int(good.sum()) / n_event_steps
            self.fpr_sum[index] += int(false_steps.sum()) / n_normal_steps
            self.episodes_per_1k_sum[index] += 1000.0 * int(starts.sum()) / n_normal_steps
            self.correct_steps[index] += int(good.sum())
            self.event_steps[index] += n_event_steps
            self.normal_fire_steps[index] += int(false_steps.sum())
            self.normal_steps[index] += n_normal_steps
            self.diagnosed_events[index] += len(diagnosed)
            self.total_events[index] += n_events
            for event in diagnosed:
                event_index = np.flatnonzero(eid == int(event))
                correct = event_index[fire[event_index] & hit3[event_index]]
                if correct.size:
                    self.delays[index].append(int(correct[0] - event_index[0]))

    def add_no_fire(
        self,
        stream_id: str,
        event_mask: np.ndarray,
        normal_mask: np.ndarray,
        evaluation_mask: np.ndarray,
        n_events: int,
    ) -> None:
        """Count a numerically failed model output as the safe silence action."""
        if stream_id in self.stream_ids:
            raise ValueError(f"duplicate stream in accumulator: {stream_id}")
        self.stream_ids.add(stream_id)
        event_steps = int((np.asarray(event_mask, bool) & evaluation_mask).sum())
        normal_steps = int((np.asarray(normal_mask, bool) & evaluation_mask).sum())
        if event_steps == 0 or normal_steps == 0:
            raise ValueError(f"ineligible replay unit reached evaluator: {stream_id}")
        self.event_steps += event_steps
        self.normal_steps += normal_steps
        self.total_events += int(n_events)

    def arrays(self) -> dict[str, np.ndarray]:
        if self.n_streams == 0:
            raise ValueError("empty curve accumulator")
        return {
            "jdr": self.jdr_sum / self.n_streams,
            "fpr": self.fpr_sum / self.n_streams,
            "event_diagnosed_fraction": np.divide(
                self.diagnosed_events,
                self.total_events,
                out=np.zeros(self.n_alpha, dtype=np.float64),
                where=self.total_events > 0,
            ),
            "first_correct_delay_median": np.asarray(
                [float(np.median(x)) if x else np.nan for x in self.delays],
                dtype=np.float64,
            ),
            "alarm_episodes_per_1000_normal": self.episodes_per_1k_sum / self.n_streams,
        }


def build_complete_curves() -> tuple[dict, dict, list[dict], list[dict]]:
    imports = _runtime_imports()
    load_stream = imports["load_stream"]
    conformal = imports["conformal"]
    r49 = imports["r49"]
    apply_overrides = imports["apply_overrides"]
    min_seed = int(imports["MIN_SEED"])
    event_ids = imports["event_ids"]
    nan_trim = imports["nan_trim"]

    manifest, entries = _load_manifest()
    expected = {x["stream_id"] for x in entries}
    baseline_scores = r49.micro_scores_conv(True)
    curves: dict[tuple[str, str, str], CurveAccumulator] = defaultdict(
        lambda: CurveAccumulator(len(ALPHAS))
    )
    coverage: dict[tuple[str, str], set[str]] = defaultdict(set)
    invalid_scores: list[dict] = []
    t0 = time.time()

    for number, entry in enumerate(entries, 1):
        stream_id = entry["stream_id"]
        timeline_path = TIMELINE / f"{stream_id}.npz"
        stream0 = load_stream(timeline_path)
        if stream0 is None:
            raise ValueError(f"timeline loader rejected admitted stream {stream_id}")
        meta = stream0["meta"]
        if meta["dataset_family"] != entry["dataset_family"]:
            raise ValueError(f"family mismatch for {stream_id}")
        stream = apply_overrides(stream0)
        family = meta["dataset_family"]
        a, b = int(meta["a"]), int(meta["b"])
        length = len(stream0["ratio_score"])
        if length != int(entry["T"]):
            raise ValueError(f"T mismatch for {stream_id}")
        evaluation_mask = np.arange(length) >= b
        event_mask = np.asarray(stream["E"], dtype=bool)
        normal_mask = np.asarray(stream["N"], dtype=bool)
        hit3 = np.asarray(stream["hit3"], dtype=bool)

        for seed in PACE_SEED_DIRS:
            raw = _load_pace_score(seed, stream_id, length)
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
                    dict(
                        training_seed=seed,
                        dataset_family=family,
                        stream_id=stream_id,
                        finite_calibration_values=len(calibration),
                        handling="invalid_score_no_fire",
                    )
                )
            else:
                curves[(seed, family, "PACE")].add(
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
            coverage[(seed, "PACE")].add(stream_id)

        channels = r49.chans_for(meta, stream_id, length, b, baseline_scores, True)
        missing_baselines = set(BASELINES) - set(channels)
        if missing_baselines:
            raise ValueError(f"baseline channels missing for {stream_id}: {sorted(missing_baselines)}")
        for method in BASELINES:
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
            coverage[("fixed", method)].add(stream_id)

        if number % 250 == 0 or number == len(entries):
            print(f"[r60] complete curves {number}/{len(entries)} {time.time() - t0:.0f}s", flush=True)

    for seed in PACE_SEED_DIRS:
        assert_exact_coverage(expected, coverage[(seed, "PACE")], f"PACE seed {seed}")
    for method in BASELINES:
        assert_exact_coverage(expected, coverage[("fixed", method)], method)
    return curves, manifest, entries, invalid_scores


def _curve_for(
    curves: dict,
    pace_seed: str,
    family: str,
    method: str,
) -> CurveAccumulator:
    key = (pace_seed, family, method) if method == "PACE" else ("fixed", family, method)
    return curves[key]


def _write_csv(
    path: Path,
    rows: list[dict],
    fieldnames: tuple[str, ...] | None = None,
) -> None:
    if not rows and fieldnames is None:
        raise ValueError(f"refusing to write empty result table {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        columns = list(rows[0]) if rows else list(fieldnames or ())
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def export_complete_results(
    curves: dict,
    out: Path,
    invalid_scores: list[dict],
) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    coverage_rows = []
    invalid_counts = defaultdict(int)
    for row in invalid_scores:
        invalid_counts[(str(row["training_seed"]), row["dataset_family"])] += 1
    for seed in PACE_SEED_DIRS:
        for family in FAMILIES:
            accumulator = curves[(seed, family, "PACE")]
            coverage_rows.append(
                dict(
                    training_seed=seed,
                    dataset_family=family,
                    method="PACE",
                    n_streams=accumulator.n_streams,
                    valid_scores=accumulator.n_streams - invalid_counts[(seed, family)],
                    invalid_score_no_fire=invalid_counts[(seed, family)],
                )
            )
    for family in FAMILIES:
        for method in BASELINES:
            accumulator = curves[("fixed", family, method)]
            coverage_rows.append(
                dict(
                    training_seed="fixed",
                    dataset_family=family,
                    method=method,
                    n_streams=accumulator.n_streams,
                    valid_scores=accumulator.n_streams,
                    invalid_score_no_fire=0,
                )
            )
    paths["coverage"] = out / "coverage.csv"
    _write_csv(paths["coverage"], coverage_rows)
    paths["invalid_score_no_fire"] = out / "invalid_score_no_fire.csv"
    _write_csv(
        paths["invalid_score_no_fire"],
        invalid_scores,
        fieldnames=(
            "training_seed",
            "dataset_family",
            "stream_id",
            "finite_calibration_values",
            "handling",
        ),
    )

    operating_rows = []
    for seed in PACE_SEED_DIRS:
        for family in FAMILIES:
            series = [("PACE", _curve_for(curves, seed, family, "PACE"))]
            if seed == "42":
                series += [(method, _curve_for(curves, seed, family, method)) for method in BASELINES]
            for method, accumulator in series:
                values = accumulator.arrays()
                for index, alpha in enumerate(ALPHAS):
                    operating_rows.append(
                        dict(
                            training_seed=(seed if method == "PACE" else "fixed"),
                            dataset_family=family,
                            method=method,
                            alpha=alpha,
                            n_streams=accumulator.n_streams,
                            jdr_at_3=round(float(values["jdr"][index]), 9),
                            fpr_n=round(float(values["fpr"][index]), 9),
                            event_diagnosed_fraction=round(float(values["event_diagnosed_fraction"][index]), 9),
                            first_correct_delay_median=(
                                round(float(values["first_correct_delay_median"][index]), 6)
                                if np.isfinite(values["first_correct_delay_median"][index])
                                else ""
                            ),
                            alarm_episodes_per_1000_normal=round(
                                float(values["alarm_episodes_per_1000_normal"][index]), 9
                            ),
                        )
                    )
    paths["operating_points"] = out / "operating_points_by_family.csv"
    _write_csv(paths["operating_points"], operating_rows)

    per_family_rows = []
    macro_rows = []
    macro_lookup: dict[tuple[str, str, float], tuple[float, float]] = {}
    per_family_lookup: dict[tuple[str, str, str, float], tuple[float, float]] = {}
    for seed in PACE_SEED_DIRS:
        for alarm_price in LAMBDAS:
            active_by_method = {}
            plus_by_method = {}
            for method in METHODS:
                active_values = []
                plus_values = []
                for family in FAMILIES:
                    values = _curve_for(curves, seed, family, method).arrays()
                    active = family_ndu(values["jdr"], values["fpr"], alarm_price, False)
                    plus = family_ndu(values["jdr"], values["fpr"], alarm_price, True)
                    active_values.append(active)
                    plus_values.append(plus)
                    per_family_lookup[(seed, family, method, alarm_price)] = (active, plus)
                    per_family_rows.append(
                        dict(
                            pace_seed=seed,
                            dataset_family=family,
                            method=method,
                            alarm_price=alarm_price,
                            active_ndu=round(active, 9),
                            ndu_plus=round(plus, 9),
                        )
                    )
                active_by_method[method] = float(np.mean(active_values))
                plus_by_method[method] = float(np.mean(plus_values))
                macro_lookup[(seed, method, alarm_price)] = (
                    active_by_method[method],
                    plus_by_method[method],
                )
            pace_active_margin = active_by_method["PACE"] - max(active_by_method[m] for m in BASELINES)
            pace_plus_margin = plus_by_method["PACE"] - max(plus_by_method[m] for m in BASELINES)
            for method in METHODS:
                macro_rows.append(
                    dict(
                        pace_seed=seed,
                        method=method,
                        alarm_price=alarm_price,
                        active_ndu=round(active_by_method[method], 9),
                        ndu_plus=round(plus_by_method[method], 9),
                        rank_active=1 + sum(v > active_by_method[method] for v in active_by_method.values()),
                        rank_ndu_plus=1 + sum(v > plus_by_method[method] for v in plus_by_method.values()),
                        pace_margin_active=(round(pace_active_margin, 9) if method == "PACE" else ""),
                        pace_margin_ndu_plus=(round(pace_plus_margin, 9) if method == "PACE" else ""),
                    )
                )
    paths["per_family_ndu"] = out / "per_family_ndu.csv"
    paths["macro_ndu"] = out / "macro_ndu.csv"
    _write_csv(paths["per_family_ndu"], per_family_rows)
    _write_csv(paths["macro_ndu"], macro_rows)

    seed_summary_rows = []
    for alarm_price in LAMBDAS:
        active = np.asarray([macro_lookup[(seed, "PACE", alarm_price)][0] for seed in PACE_SEED_DIRS])
        plus = np.asarray([macro_lookup[(seed, "PACE", alarm_price)][1] for seed in PACE_SEED_DIRS])
        seed_summary_rows.append(
            dict(
                alarm_price=alarm_price,
                active_mean=round(float(active.mean()), 9),
                active_std=round(float(active.std()), 9),
                active_min=round(float(active.min()), 9),
                active_max=round(float(active.max()), 9),
                ndu_plus_mean=round(float(plus.mean()), 9),
                ndu_plus_std=round(float(plus.std()), 9),
                ndu_plus_min=round(float(plus.min()), 9),
                ndu_plus_max=round(float(plus.max()), 9),
            )
        )
    paths["seed_summary"] = out / "pace_training_seed_summary.csv"
    _write_csv(paths["seed_summary"], seed_summary_rows)

    regret_rows = []
    for seed in PACE_SEED_DIRS:
        for alarm_price in (0.2, 0.5, 1.0, 2.0):
            for family in FAMILIES:
                active = {m: per_family_lookup[(seed, family, m, alarm_price)][0] for m in METHODS}
                plus = {m: per_family_lookup[(seed, family, m, alarm_price)][1] for m in METHODS}
                best_active, best_plus = max(active.values()), max(plus.values())
                for method in METHODS:
                    regret_rows.append(
                        dict(
                            pace_seed=seed,
                            dataset_family=family,
                            method=method,
                            alarm_price=alarm_price,
                            active_regret=round(best_active - active[method], 9),
                            ndu_plus_regret=round(best_plus - plus[method], 9),
                        )
                    )
    paths["regret"] = out / "per_family_regret.csv"
    _write_csv(paths["regret"], regret_rows)

    lofo_rows = []
    for seed in PACE_SEED_DIRS:
        for alarm_price in (0.2, 0.5, 1.0, 2.0):
            for dropped in FAMILIES:
                kept = [f for f in FAMILIES if f != dropped]
                active = {
                    method: float(np.mean([per_family_lookup[(seed, f, method, alarm_price)][0] for f in kept]))
                    for method in METHODS
                }
                plus = {
                    method: float(np.mean([per_family_lookup[(seed, f, method, alarm_price)][1] for f in kept]))
                    for method in METHODS
                }
                best_active_baseline = max(BASELINES, key=lambda m: active[m])
                best_plus_baseline = max(BASELINES, key=lambda m: plus[m])
                lofo_rows.append(
                    dict(
                        pace_seed=seed,
                        alarm_price=alarm_price,
                        dropped_family=dropped,
                        pace_rank_active=1 + sum(active[m] > active["PACE"] for m in BASELINES),
                        best_active_baseline=best_active_baseline,
                        observed_margin_active=round(active["PACE"] - active[best_active_baseline], 9),
                        pace_rank_ndu_plus=1 + sum(plus[m] > plus["PACE"] for m in BASELINES),
                        best_ndu_plus_baseline=best_plus_baseline,
                        observed_margin_ndu_plus=round(plus["PACE"] - plus[best_plus_baseline], 9),
                    )
                )
    paths["lofo"] = out / "leave_one_family_out.csv"
    _write_csv(paths["lofo"], lofo_rows)

    capability_family_rows = []
    capability_macro_rows = []
    for seed in PACE_SEED_DIRS:
        for method in METHODS:
            for budget in BUDGETS:
                family_values = []
                for family in FAMILIES:
                    values = _curve_for(curves, seed, family, method).arrays()
                    value, selected = capability_at_budget(
                        np.asarray(ALPHAS), values["fpr"], values["jdr"], budget
                    )
                    family_values.append(value)
                    capability_family_rows.append(
                        dict(
                            pace_seed=seed,
                            dataset_family=family,
                            method=method,
                            fpr_budget=budget,
                            jdr_cap=round(value, 9),
                            selected_alpha=(selected if selected is not None else "no_fire"),
                        )
                    )
                capability_macro_rows.append(
                    dict(
                        pace_seed=seed,
                        method=method,
                        fpr_budget=budget,
                        macro_jdr_cap=round(float(np.mean(family_values)), 9),
                    )
                )
    paths["capability_by_family"] = out / "fixed_budget_capability_by_family.csv"
    paths["capability_macro"] = out / "fixed_budget_capability_macro.csv"
    _write_csv(paths["capability_by_family"], capability_family_rows)
    _write_csv(paths["capability_macro"], capability_macro_rows)

    aggregation_rows = []
    for seed in PACE_SEED_DIRS:
        for method in METHODS:
            accumulators = [_curve_for(curves, seed, family, method) for family in FAMILIES]
            for alarm_price in LAMBDA_SLICES:
                family_active = []
                family_plus = []
                for accumulator in accumulators:
                    values = accumulator.arrays()
                    family_active.append(family_ndu(values["jdr"], values["fpr"], alarm_price, False))
                    family_plus.append(family_ndu(values["jdr"], values["fpr"], alarm_price, True))
                stream_jdr = sum(a.jdr_sum for a in accumulators) / sum(a.n_streams for a in accumulators)
                stream_fpr = sum(a.fpr_sum for a in accumulators) / sum(a.n_streams for a in accumulators)
                global_jdr = sum(a.correct_steps for a in accumulators) / sum(a.event_steps for a in accumulators)
                global_fpr = sum(a.normal_fire_steps for a in accumulators) / sum(a.normal_steps for a in accumulators)
                aggregation_rows.append(
                    dict(
                        pace_seed=seed,
                        method=method,
                        alarm_price=alarm_price,
                        family_first_active=round(float(np.mean(family_active)), 9),
                        family_first_ndu_plus=round(float(np.mean(family_plus)), 9),
                        stream_weighted_active=round(family_ndu(stream_jdr, stream_fpr, alarm_price, False), 9),
                        stream_weighted_ndu_plus=round(family_ndu(stream_jdr, stream_fpr, alarm_price, True), 9),
                        global_timestamp_active=round(family_ndu(global_jdr, global_fpr, alarm_price, False), 9),
                        global_timestamp_ndu_plus=round(family_ndu(global_jdr, global_fpr, alarm_price, True), 9),
                    )
                )
    paths["aggregation"] = out / "aggregation_sensitivity.csv"
    _write_csv(paths["aggregation"], aggregation_rows)

    pareto_rows = []
    for seed in PACE_SEED_DIRS:
        for method in METHODS:
            jdr = np.mean(
                np.stack([_curve_for(curves, seed, f, method).arrays()["jdr"] for f in FAMILIES]), axis=0
            )
            fpr = np.mean(
                np.stack([_curve_for(curves, seed, f, method).arrays()["fpr"] for f in FAMILIES]), axis=0
            )
            frontier = pareto_mask(fpr, jdr)
            for index, alpha in enumerate(ALPHAS):
                pareto_rows.append(
                    dict(
                        pace_seed=seed,
                        method=method,
                        alpha=alpha,
                        macro_fpr_n=round(float(fpr[index]), 9),
                        macro_jdr_at_3=round(float(jdr[index]), 9),
                        pareto_frontier=bool(frontier[index]),
                    )
                )
    paths["pareto"] = out / "macro_pareto_points.csv"
    _write_csv(paths["pareto"], pareto_rows)

    _plot_ndu(curves, out)
    _plot_pareto(curves, out)
    paths["ndu_figure_pdf"] = out / "fig_deterministic_ndu.pdf"
    paths["ndu_figure_png"] = out / "fig_deterministic_ndu.png"
    paths["active_figure_pdf"] = out / "fig_ndu_active.pdf"
    paths["ndu_plus_figure_pdf"] = out / "fig_ndu_nduplus.pdf"
    paths["pareto_figure_pdf"] = out / "fig_fpr_jdr_pareto.pdf"
    paths["pareto_figure_png"] = out / "fig_fpr_jdr_pareto.png"
    return paths


def _plot_ndu(curves: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {
        "PACE": ("#c1121f", "PACE (seed mean)"),
        "TSAD-TranAD": ("#0353a4", "TranAD"),
        "Domain-BOCPD": ("#2a9d8f", "BOCPD"),
        "Domain-MTGFlow": ("#e09f3e", "MTGFlow"),
        "Domain-D3R": ("#7b2cbf", "D3R"),
    }
    def draw(axis, silence: bool, title: str) -> None:
        pace_seed_curves = []
        for seed in PACE_SEED_DIRS:
            values = []
            for alarm_price in LAMBDAS:
                family_values = []
                for family in FAMILIES:
                    curve = _curve_for(curves, seed, family, "PACE").arrays()
                    family_values.append(
                        family_ndu(curve["jdr"], curve["fpr"], alarm_price, silence)
                    )
                values.append(float(np.mean(family_values)))
            pace_seed_curves.append(values)
        pace_seed_curves = np.asarray(pace_seed_curves)
        color, label = styles["PACE"]
        axis.plot(LAMBDAS, pace_seed_curves.mean(axis=0), color=color, lw=2.4, label=label, zorder=5)
        axis.fill_between(
            LAMBDAS,
            pace_seed_curves.min(axis=0),
            pace_seed_curves.max(axis=0),
            color=color,
            alpha=0.14,
            linewidth=0,
            label="PACE seed range",
        )
        for method in BASELINES:
            values = []
            for alarm_price in LAMBDAS:
                family_values = []
                for family in FAMILIES:
                    curve = _curve_for(curves, "42", family, method).arrays()
                    family_values.append(
                        family_ndu(curve["jdr"], curve["fpr"], alarm_price, silence)
                    )
                values.append(float(np.mean(family_values)))
            color, label = styles[method]
            axis.plot(LAMBDAS, values, color=color, lw=1.25, label=label)
        axis.axhline(0, color="black", lw=0.55, ls=":")
        axis.set(xlabel="alarm price λ", ylabel=title, xlim=(0, 2))
        axis.grid(True, lw=0.3, alpha=0.35)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), dpi=300)
    for axis, silence, title in zip(
        axes,
        (False, True),
        ("Active-policy NDU", "Silence-inclusive NDU+"),
    ):
        draw(axis, silence, title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7, ncol=3, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.84), pad=0.5)
    fig.savefig(out / "fig_deterministic_ndu.pdf")
    fig.savefig(out / "fig_deterministic_ndu.png", dpi=300)
    plt.close(fig)

    for silence, title, filename in (
        (False, "Active-policy NDU", "fig_ndu_active.pdf"),
        (True, "Silence-inclusive NDU+", "fig_ndu_nduplus.pdf"),
    ):
        single, axis = plt.subplots(figsize=(3.4, 2.5), dpi=300)
        draw(axis, silence, title)
        axis.legend(frameon=False, fontsize=6, ncol=2, loc="best")
        single.tight_layout(pad=0.35)
        single.savefig(out / filename)
        plt.close(single)


def _plot_pareto(curves: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "PACE": "#c1121f",
        "TSAD-TranAD": "#0353a4",
        "Domain-BOCPD": "#2a9d8f",
        "Domain-MTGFlow": "#e09f3e",
        "Domain-D3R": "#7b2cbf",
    }
    labels = {
        "PACE": "PACE (seed mean)",
        "TSAD-TranAD": "TranAD",
        "Domain-BOCPD": "BOCPD",
        "Domain-MTGFlow": "MTGFlow",
        "Domain-D3R": "D3R",
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), dpi=300)
    for axis, xmax, title in zip(
        axes,
        (0.75, 0.10),
        ("Complete macro operating range", r"Low-alarm region ($\mathrm{FPR}_N\leq0.10$)"),
    ):
        for method in METHODS:
            if method == "PACE":
                js, fs = [], []
                for seed in PACE_SEED_DIRS:
                    js.append(
                        np.mean(
                            np.stack([_curve_for(curves, seed, f, method).arrays()["jdr"] for f in FAMILIES]),
                            axis=0,
                        )
                    )
                    fs.append(
                        np.mean(
                            np.stack([_curve_for(curves, seed, f, method).arrays()["fpr"] for f in FAMILIES]),
                            axis=0,
                        )
                    )
                jdr, fpr = np.mean(js, axis=0), np.mean(fs, axis=0)
            else:
                jdr = np.mean(
                    np.stack([_curve_for(curves, "42", f, method).arrays()["jdr"] for f in FAMILIES]), axis=0
                )
                fpr = np.mean(
                    np.stack([_curve_for(curves, "42", f, method).arrays()["fpr"] for f in FAMILIES]), axis=0
                )
            frontier = pareto_mask(fpr, jdr)
            order = np.argsort(fpr[frontier])
            fx, fy = fpr[frontier][order], jdr[frontier][order]
            visible = fx <= xmax
            axis.plot(fx[visible], fy[visible], color=colors[method], lw=(2.2 if method == "PACE" else 1.25), label=labels[method])
            axis.scatter(fx[visible], fy[visible], color=colors[method], s=(12 if method == "PACE" else 7), alpha=0.85)
        for budget in BUDGETS:
            if budget <= xmax:
                axis.axvline(budget, color="0.55", lw=0.45, ls=":")
        axis.set(xlim=(0, xmax), xlabel="macro FPR_N", ylabel="macro JDR@3")
        axis.set_title(title, fontsize=8)
        axis.grid(True, lw=0.3, alpha=0.35)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, frameon=False, fontsize=7, ncol=5, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.87), pad=0.5)
    fig.savefig(out / "fig_fpr_jdr_pareto.pdf")
    fig.savefig(out / "fig_fpr_jdr_pareto.png", dpi=300)
    plt.close(fig)


@dataclass
class RQ4Accumulator:
    stream_ids: set[str] = field(default_factory=set)
    deployable: int = 0
    selected_alpha: list[float] = field(default_factory=list)
    fpr: list[float] = field(default_factory=list)
    violation: list[float] = field(default_factory=list)
    episodes_per_1k: list[float] = field(default_factory=list)
    delays: list[int] = field(default_factory=list)
    total_events: int = 0
    diagnosed_events: int = 0

    def add_present(self, stream_id: str) -> None:
        self.stream_ids.add(stream_id)

    def add_result(self, alpha: float, stats: tuple[float, float, list[int], int]) -> None:
        fpr, episodes, delays, n_events = stats
        self.deployable += 1
        self.selected_alpha.append(float(alpha))
        self.fpr.append(float(fpr))
        self.violation.append(float(fpr > RQ4_BETA))
        self.episodes_per_1k.append(float(episodes))
        self.delays.extend(delays)
        self.total_events += int(n_events)
        self.diagnosed_events += len(delays)


def run_rq4(entries: list[dict], out: Path) -> tuple[Path, Path]:
    imports = _runtime_imports()
    load_stream = imports["load_stream"]
    conformal = imports["conformal"]
    relock_confirmation = imports["relock_confirmation"]
    apply_overrides = imports["apply_overrides"]
    min_seed = int(imports["MIN_SEED"])
    event_ids = imports["event_ids"]
    build_baseline_channels = imports["build_baseline_channels"]
    load_micro_pools = imports["load_micro_pools"]
    nan_trim = imports["nan_trim"]
    rq4_stats = imports["rq4_stats"]
    alpha_for = imports["alpha_for"]
    regulated_fire = imports["regulated_fire"]
    trim_cal = imports["trim_cal"]

    micro_pools, pools = load_micro_pools()
    pool_curves: dict[str, tuple[np.ndarray, dict[float, float]] | None] = {}
    acc: dict[tuple[str, str, str], RQ4Accumulator] = defaultdict(RQ4Accumulator)
    expected = {x["stream_id"] for x in entries}
    t0 = time.time()
    for number, entry in enumerate(entries, 1):
        stream_id = entry["stream_id"]
        stream0 = load_stream(TIMELINE / f"{stream_id}.npz")
        stream = apply_overrides(stream0)
        meta = stream0["meta"]
        family = meta["dataset_family"]
        a, b = int(meta["a"]), int(meta["b"])
        length = len(stream0["ratio_score"])
        split = a + int(floor(RQ4_VAL_FRAC * (b - a)))
        event_mask = np.asarray(stream["E"], dtype=bool)
        normal_mask = np.asarray(stream["N"], dtype=bool)
        hit3 = np.asarray(stream["hit3"], dtype=bool)
        validation_mask = (np.arange(length) >= split) & (np.arange(length) < b)
        test_mask = np.arange(length) >= b
        confirmation = relock_confirmation(stream0, a, split)["confirm"]

        for seed in PACE_SEED_DIRS:
            for variant in RQ4_PACE_VARIANTS:
                acc[(seed, family, variant)].add_present(stream_id)
            score = nan_trim(_load_pace_score(seed, stream_id, length), a, split)
            fit_calibration = score[a:split][np.isfinite(score[a:split])]
            if len(fit_calibration) < min_seed or int(validation_mask.sum()) < RQ4_VAL_MIN:
                continue
            route = np.zeros(length, dtype=np.int64)
            no_ultra = np.zeros(length, dtype=bool)
            for variant in RQ4_PACE_VARIANTS:
                confirmation_mask = rq4_confirmation_mask(variant, confirmation)
                validation_fpr = {}
                for alpha in ALPHAS:
                    threshold = conformal(fit_calibration, alpha)
                    base = np.isfinite(score) & (score > threshold)
                    fire = base & confirmation_mask
                    validation_fpr[alpha] = (
                        float((fire & validation_mask).sum()) / int(validation_mask.sum())
                    )
                selected = alpha_for(validation_fpr, RQ4_BETA, "reg")
                threshold = conformal(fit_calibration, selected)
                fire = regulated_fire(
                    [(threshold, score)],
                    route,
                    confirmation_mask,
                    no_ultra,
                    b,
                    length,
                    "disj",
                    RQ4_BETA,
                    True,
                ) & test_mask
                acc[(seed, family, variant)].add_result(
                    selected,
                    rq4_stats(fire, event_mask, normal_mask, hit3, b, length),
                )

        channels = build_baseline_channels(meta, stream_id, length, b, micro_pools, pools)
        missing = set(BASELINES) - set(channels)
        if missing:
            raise ValueError(f"RQ4 baseline channels missing for {stream_id}: {sorted(missing)}")
        for method in BASELINES:
            cell = acc[("fixed", family, method)]
            cell.add_present(stream_id)
            full, _seed, pool_key, raw = channels[method]
            if pool_key not in pool_curves:
                pool = np.asarray(raw, dtype=np.float64)
                pool = pool[np.isfinite(pool)]
                pool_split = int(floor(RQ4_VAL_FRAC * len(pool)))
                fit_calibration = trim_cal(pool[:pool_split])
                validation = pool[pool_split:]
                if len(validation) < RQ4_VAL_MIN or len(fit_calibration) < min_seed:
                    pool_curves[pool_key] = None
                else:
                    pool_curves[pool_key] = (
                        fit_calibration,
                        {
                            alpha: float(np.mean(validation > conformal(fit_calibration, alpha)))
                            for alpha in ALPHAS
                        },
                    )
            pool_curve = pool_curves[pool_key]
            if pool_curve is None:
                continue
            fit_calibration, validation_fpr = pool_curve
            selected = alpha_for(validation_fpr, RQ4_BETA, "reg")
            threshold = conformal(fit_calibration, selected)
            fire = regulated_fire(
                [(threshold, full)],
                np.zeros(length, dtype=np.int64),
                np.ones(length, dtype=bool),
                np.zeros(length, dtype=bool),
                b,
                length,
                "disj",
                RQ4_BETA,
                True,
            ) & test_mask
            cell.add_result(selected, rq4_stats(fire, event_mask, normal_mask, hit3, b, length))

        if number % 500 == 0 or number == len(entries):
            print(f"[r60] RQ4 {number}/{len(entries)} {time.time() - t0:.0f}s", flush=True)

    for seed in PACE_SEED_DIRS:
        for variant in RQ4_PACE_VARIANTS:
            observed = set().union(
                *(acc[(seed, family, variant)].stream_ids for family in FAMILIES)
            )
            assert_exact_coverage(expected, observed, f"RQ4 PACE seed {seed} {variant}")
    for method in BASELINES:
        observed = set().union(*(acc[("fixed", family, method)].stream_ids for family in FAMILIES))
        assert_exact_coverage(expected, observed, f"RQ4 {method}")

    family_rows = []
    for seed in PACE_SEED_DIRS:
        for family in FAMILIES:
            cells = [
                ("PACE", variant, acc[(seed, family, variant)])
                for variant in RQ4_PACE_VARIANTS
            ]
            if seed == "42":
                cells += [
                    (method, "fixed", acc[("fixed", family, method)])
                    for method in BASELINES
                ]
            for method, pace_variant, cell in cells:
                has = cell.deployable > 0
                family_rows.append(
                    dict(
                        training_seed=(seed if method == "PACE" else "fixed"),
                        dataset_family=family,
                        method=method,
                        pace_variant=pace_variant,
                        n_streams=len(cell.stream_ids),
                        n_deployable=cell.deployable,
                        n_val_short=len(cell.stream_ids) - cell.deployable,
                        selected_alpha_mean=(round(float(np.mean(cell.selected_alpha)), 9) if has else ""),
                        realised_fpr_n=(round(float(np.mean(cell.fpr)), 9) if has else ""),
                        violation_rate=(round(float(np.mean(cell.violation)), 9) if has else ""),
                        alarm_episodes_per_1000=(round(float(np.mean(cell.episodes_per_1k)), 9) if has else ""),
                        diagnosed_fraction=(
                            round(cell.diagnosed_events / cell.total_events, 9)
                            if cell.total_events
                            else ""
                        ),
                        first_correct_delay_median=(
                            round(float(np.median(cell.delays)), 6) if cell.delays else ""
                        ),
                    )
                )
    family_path = out / "rq4_validation_locked_by_family.csv"
    _write_csv(family_path, family_rows)

    matched_families = [
        family
        for family in FAMILIES
        if all(
            acc[(seed, family, variant)].deployable > 0
            for seed in PACE_SEED_DIRS
            for variant in RQ4_PACE_VARIANTS
        )
        and all(acc[("fixed", family, method)].deployable > 0 for method in BASELINES)
    ]
    macro_rows = []
    for seed in PACE_SEED_DIRS:
        method_variants = [("PACE", variant) for variant in RQ4_PACE_VARIANTS]
        method_variants += [(method, "fixed") for method in BASELINES]
        for method, pace_variant in method_variants:
            cells = []
            for family in matched_families:
                if method == "PACE":
                    cells.append(acc[(seed, family, pace_variant)])
                else:
                    cells.append(acc[("fixed", family, method)])
            macro_rows.append(
                dict(
                    pace_seed=seed,
                    method=method,
                    pace_variant=pace_variant,
                    beta=RQ4_BETA,
                    matched_families=len(matched_families),
                    family_names="|".join(matched_families),
                    selected_alpha_mean=round(float(np.mean([np.mean(c.selected_alpha) for c in cells])), 9),
                    realised_fpr_n=round(float(np.mean([np.mean(c.fpr) for c in cells])), 9),
                    violation_rate=round(float(np.mean([np.mean(c.violation) for c in cells])), 9),
                    alarm_episodes_per_1000=round(
                        float(np.mean([np.mean(c.episodes_per_1k) for c in cells])), 9
                    ),
                    diagnosed_fraction=round(
                        float(np.mean([c.diagnosed_events / c.total_events for c in cells])), 9
                    ),
                    first_correct_delay_median=round(
                        float(np.median([np.median(c.delays) for c in cells if c.delays])), 6
                    ),
                )
            )
    macro_path = out / "rq4_validation_locked_macro.csv"
    _write_csv(macro_path, macro_rows)
    return family_path, macro_path


def _print_key_results(out: Path) -> None:
    import pandas as pd

    macro = pd.read_csv(out / "macro_ndu.csv")
    capability = pd.read_csv(out / "fixed_budget_capability_macro.csv")
    rq4 = pd.read_csv(out / "rq4_validation_locked_macro.csv")
    print("\n== deterministic benchmark key slices ==")
    print(
        macro[
            macro["alarm_price"].isin(LAMBDA_SLICES)
            & ((macro["method"] == "PACE") | (macro["pace_seed"] == 42))
        ][["pace_seed", "method", "alarm_price", "active_ndu", "ndu_plus", "rank_active"]]
        .to_string(index=False)
    )
    print("\n== fixed-budget capability ==")
    print(
        capability[
            (capability["method"] == "PACE") | (capability["pace_seed"] == 42)
        ].to_string(index=False)
    )
    print("\n== RQ4 validation-locked macro ==")
    print(rq4[(rq4["method"] == "PACE") | (rq4["pace_seed"] == 42)].to_string(index=False))


def run(output_dir: Path = DEFAULT_OUT) -> None:
    started = time.time()
    curves, manifest, entries, invalid_scores = build_complete_curves()
    paths = export_complete_results(curves, output_dir, invalid_scores)
    rq4_family, rq4_macro = run_rq4(entries, output_dir)
    paths["rq4_by_family"] = rq4_family
    paths["rq4_macro"] = rq4_macro
    summary = {
        "schema_version": "pace-deterministic-benchmark-v1",
        "interpretation": "deterministic point estimates on the complete fixed audited benchmark panel",
        "bootstrap_used": False,
        "manifest_aggregate_sha256": manifest["aggregate_sha256"],
        "admitted_streams": len(entries),
        "admitted_families": list(FAMILIES),
        "invalid_score_no_fire_count": len(invalid_scores),
        "pace_training_seeds": [int(x) for x in PACE_SEED_DIRS],
        "alphas": list(ALPHAS),
        "alarm_prices": list(LAMBDAS),
        "fpr_budgets": list(BUDGETS),
        "rq4_beta": RQ4_BETA,
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "elapsed_seconds": round(time.time() - started, 3),
        "outputs": {key: str(path.resolve()) for key, path in paths.items()},
    }
    summary_path = output_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    _print_key_results(output_dir)
    print(f"\n[R60-DONE] {summary['elapsed_seconds']:.1f}s -> {output_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    arguments = parser.parse_args()
    run(arguments.output_dir)
