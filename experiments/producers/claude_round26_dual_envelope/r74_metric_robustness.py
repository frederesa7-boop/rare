"""Final-model metric robustness on the complete audited panel.

The two outcome definitions share the same normal-alarm price and family-first
maximization. Pointwise NDU+ counts root-correct fault steps. The companion
event utility counts incident episodes with at least one root-correct alarm.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def metric_utility(outcome: np.ndarray, fpr: np.ndarray, alarm_price: float) -> float:
    """Maximise a priced outcome curve with the no-fire action included."""
    outcome = np.asarray(outcome, dtype=np.float64)
    fpr = np.asarray(fpr, dtype=np.float64)
    if outcome.shape != fpr.shape or outcome.size == 0:
        raise ValueError("outcome and FPR curves must be non-empty and shape-matched")
    return max(float(np.max(outcome - float(alarm_price) * fpr)), 0.0)


def family_first_utility(curves: list[tuple[np.ndarray, np.ndarray]], alarm_price: float) -> float:
    if not curves:
        raise ValueError("at least one family curve is required")
    return float(np.mean([metric_utility(y, fpr, alarm_price) for y, fpr in curves]))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("metric robustness produced no rows")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run() -> tuple[Path, Path]:
    here = Path(__file__).resolve().parent
    import r60_deterministic_benchmark as r60

    r60.PACE_SEED_DIRS = {
        "42": here / "results" / "twobranch_s42_nolocal",
        "43": here / "results" / "twobranch_s43_nolocal",
        "44": here / "results" / "twobranch_s44_nolocal",
    }
    curves, _manifest, _entries, _invalid = r60.build_complete_curves()
    seeds = tuple(r60.PACE_SEED_DIRS)
    metrics = {
        "Pointwise NDU+": "jdr",
        "Event-diagnosed utility": "event_diagnosed_fraction",
    }
    rows = []
    for metric_label, outcome_key in metrics.items():
        for alarm_price in r60.LAMBDAS:
            for seed in seeds:
                family_curves = []
                for family in r60.FAMILIES:
                    arrays = curves[(seed, family, "PACE")].arrays()
                    family_curves.append((arrays[outcome_key], arrays["fpr"]))
                rows.append(
                    {
                        "metric": metric_label,
                        "pace_seed": seed,
                        "method": "PACE",
                        "alarm_price": alarm_price,
                        "utility": round(
                            family_first_utility(family_curves, alarm_price), 9
                        ),
                    }
                )
            for method in r60.BASELINES:
                family_curves = []
                for family in r60.FAMILIES:
                    arrays = curves[("fixed", family, method)].arrays()
                    family_curves.append((arrays[outcome_key], arrays["fpr"]))
                rows.append(
                    {
                        "metric": metric_label,
                        "pace_seed": "fixed",
                        "method": method,
                        "alarm_price": alarm_price,
                        "utility": round(
                            family_first_utility(family_curves, alarm_price), 9
                        ),
                    }
                )

    out = here / "results"
    csv_path = out / "r74_metric_robustness.csv"
    fig_path = out / "fig_metric_robustness.pdf"
    _write_csv(csv_path, rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "PACE": "#c0392b",
        "TSAD-TranAD": "#2c5f8a",
        "Domain-BOCPD": "#2e8b57",
        "Domain-MTGFlow": "#7d5ba6",
        "Domain-D3R": "#d18f00",
    }
    display = {
        "PACE": "PACE",
        "TSAD-TranAD": "TranAD",
        "Domain-BOCPD": "BOCPD",
        "Domain-MTGFlow": "MTGFlow",
        "Domain-D3R": "D3R",
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.55), dpi=300, sharex=True)
    for axis, metric_label in zip(axes, metrics):
        for method in ("PACE",) + tuple(r60.BASELINES):
            if method == "PACE":
                seed_lines = []
                for seed in seeds:
                    values = [
                        float(row["utility"])
                        for row in rows
                        if row["metric"] == metric_label
                        and row["method"] == method
                        and row["pace_seed"] == seed
                    ]
                    seed_lines.append(values)
                values = np.asarray(seed_lines, dtype=float)
                axis.plot(
                    r60.LAMBDAS,
                    values.mean(axis=0),
                    color=colors[method],
                    lw=1.8,
                    label=display[method],
                    zorder=5,
                )
                axis.fill_between(
                    r60.LAMBDAS,
                    values.min(axis=0),
                    values.max(axis=0),
                    color=colors[method],
                    alpha=0.14,
                    linewidth=0,
                )
            else:
                values = [
                    float(row["utility"])
                    for row in rows
                    if row["metric"] == metric_label and row["method"] == method
                ]
                axis.plot(
                    r60.LAMBDAS,
                    values,
                    color=colors[method],
                    lw=1.1,
                    ls="--" if method in ("TSAD-TranAD", "Domain-MTGFlow") else "-.",
                    label=display[method],
                )
        axis.set_title(metric_label, fontsize=8)
        axis.set_xlabel(r"Alarm price $\lambda$", fontsize=7)
        axis.grid(True, color="0.9", lw=0.5)
        axis.tick_params(labelsize=6)
        axis.set_xlim(0.0, 2.0)
        axis.set_ylim(bottom=0.0)
    axes[0].set_ylabel("Family-macro utility", fontsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=5,
        fontsize=6,
        frameon=False,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89), pad=0.35, w_pad=0.7)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    for metric_label in metrics:
        for alarm_price in (0.5, 1.0):
            subset = [
                row
                for row in rows
                if row["metric"] == metric_label and row["alarm_price"] == alarm_price
            ]
            pace = np.mean(
                [float(row["utility"]) for row in subset if row["method"] == "PACE"]
            )
            baseline = max(
                float(row["utility"]) for row in subset if row["method"] != "PACE"
            )
            print(
                f"[r74] {metric_label} lambda={alarm_price}: "
                f"PACE={pace:.4f} best_baseline={baseline:.4f} margin={pace-baseline:+.4f}"
            )
    print(f"[r74-done] rows={len(rows)} figure={fig_path.name}")
    return csv_path, fig_path


if __name__ == "__main__":
    run()
