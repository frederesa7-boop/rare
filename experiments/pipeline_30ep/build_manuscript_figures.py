"""Render the R1 statistical figures and the supplementary GAIA trace from frozen inputs."""
import argparse
import csv
from io import BytesIO
import re
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from companion_outcomes import draw_outcomes, write_outcome_table

BLUE = "#1F5AA6"
ORANGE = "#C55A11"
GREY = "#5B6573"
GREEN = "#168A70"
PURPLE = "#A45B8C"


def configure():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.2,
        "axes.titlesize": 9.2, "axes.titleweight": "normal",
        "axes.labelsize": 8.3, "legend.fontsize": 7.6, "xtick.labelsize": 7.7,
        "ytick.labelsize": 7.7, "mathtext.fontset": "dejavusans",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#5E6670", "axes.linewidth": 0.70,
        "axes.axisbelow": True, "axes.grid": True, "grid.color": "#D8DEE6",
        "grid.alpha": 0.58, "grid.linewidth": 0.45, "legend.frameon": False,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.25, "pdf.fonttype": 42,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def draw_cost(here, out):
    data = pd.read_csv(here.parent / "scorecard_audit_20261203/grid_scores.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.20, 2.58), sharey=True)
    fig.subplots_adjust(left=.10, right=.985, bottom=.19, top=.76, wspace=.13)
    panels = [("own_envelope", "(c) Own-envelope selection"),
              ("leave_one_family", "(d) Cross-family LOFO")]
    settings = [
        ("none", .5, "full_minus_external", BLUE, "-", r"Full ($\mu=0.5$)"),
        ("none", .5, "HG", ORANGE, "--", r"$H\wedge G$ ($\mu=0.5$)"),
        ("none", 0., "full_minus_external", GREY, "-.", r"Full ($\mu=0$)"),
        ("GAIA", .5, "full_minus_external", GREEN, ":", r"Full without GAIA ($\mu=0.5$)"),
    ]
    for ax, (protocol, title) in zip(axes, panels):
        for excluded, mu, measure, color, style, label in settings:
            rows = data[(data.excluded == excluded) & (data.mu == mu)
                        & (data.protocol == protocol)].sort_values("price")
            assert len(rows) == 61 and np.allclose(rows.price, np.linspace(0, 3, 61))
            values = rows[measure] if measure != "HG" else rows.HG - rows.external_U
            assert np.isfinite(values).all()
            ax.plot(rows.price, values, color=color, ls=style, label=label,
                    lw=1.65 if measure == "full_minus_external" and excluded == "none" and mu == .5 else 1.27)
        ax.axhline(0, color="#5E6670", linewidth=.65, zorder=1)
        ax.set(title=title, xlim=(0, 3), ylim=(-.092, .072), xlabel=r"Normal-firing cost $\lambda$")
        ax.set_xticks(np.arange(0, 3.1, .5), ["0", "0.5", "1", "1.5", "2", "2.5", "3"])
        ax.set_yticks([-.08, -.04, 0., .04])
    axes[0].set_ylabel(r"Utility margin $\Delta U_3$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.53,1.005), ncol=4, handlelength=2.65, columnspacing=1.35)
    fig.savefig(out, format="pdf")
    plt.close(fig)


def draw_runtime(here, out):
    # The PGF archive preserves the three published *means*; original Fig. 9b used medians.
    old = (here / "figures_tex/Figure_07_runtime_scaling.tex").read_text(encoding="utf-8")
    coords = re.search(r"\bcoordinates\s*\{([^}]*)\}", old).group(1)
    pairs = np.array(re.findall(r"\(([\d.]+),\s*([\d.]+)\)", coords), dtype=float)
    channels, means = pairs.T
    assert pairs.shape == (3, 2) and np.all(channels[1:] > channels[:-1])

    fig, ax = plt.subplots(figsize=(3.45, 1.94))
    fig.subplots_adjust(left=.165, right=.967, bottom=.29, top=.97)
    ax.plot(channels, means, color=GREEN, marker="o", markerfacecolor="white",
            markeredgewidth=.9, markersize=3.7, lw=1.25)
    ax.set(xticks=channels, xlim=(0, 272), yticks=[0, 4, 8, 12], ylim=(0, 13.1),
           xlabel=r"Telemetry channels $C$", ylabel="Mean latency (ms/step)")
    fig.savefig(out)
    plt.close(fig)


_OCHRE = "#C89731"
_GRID = "#DADFE5"
_FAMILIES = ["RCAEval", "WADI", "SWaT", "Nezha", "PetShop", "Eadro", "DejaVu", "LEMMA", "GAIA"]
_GATES = ["ACI", "CUSUM", "Split-conformal", "SPRT"]
_DETECTORS = ["TranAD", "Domain-BOCPD", "MTGFlow", "D3R"]


def _axes(axis, grid_axis):
    axis.grid(False)
    axis.set_axisbelow(True)
    axis.grid(True, axis=grid_axis, color=_GRID, linewidth=0.5)
    for side in ("left", "bottom"):
        axis.spines[side].set(color="#75808C", linewidth=0.65)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(labelsize=8.3, length=2.7, width=0.55, color="#75808C", pad=2.3)


def _legend(axis, columns, y=1.025):
    return axis.legend(loc="lower center", bbox_to_anchor=(0.50, y), ncol=columns,
                       borderaxespad=0, frameon=False, handlelength=1.45, labelspacing=0.28,
                       columnspacing=0.8, handletextpad=0.42, fontsize=8.1)


def draw_family(here, out):
    rows = pd.read_csv(here / "revised_per_family_matrix.csv")
    rows = rows[(rows.protocol == "leave_one_family") & np.isclose(rows.lam, 0.5)
                & np.isclose(rows.mu, 0.5)]
    utilities = rows.pivot(index="family", columns="method", values="U").loc[_FAMILIES]
    # Choose the comparator after averaging each method for the Macro-9 row.
    utilities.loc["Macro-9"] = utilities.mean()
    grid = pd.read_csv(here.parent / "revision_assessment_20261203" / "FAULT_COST_GRID.csv")
    grid = grid[grid.protocol == "leave_one_family"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.38))
    fig.subplots_adjust(left=0.118, right=0.983, bottom=0.147, top=0.765, wspace=0.40)
    _axes(left, "x")
    _axes(right, "y")
    left.set_title("(a) Held-out utility by family", y=1.30, fontsize=9, fontweight="normal", pad=0)
    right.set_title("(b) Held-out utility margin", y=1.30, fontsize=9, fontweight="normal", pad=0)
    positions = np.array([10.5, 9.5, 8.5, 7.5, 5.75, 4.75, 3.75, 2.75, 1.75, 0.25])
    groups = [(utilities["Full"], "Full", "o", BLUE),
              (utilities["H&G"], r"$H \wedge G$", "s", ORANGE),
              (utilities[_GATES].max(axis=1), "Best gate", "^", GREEN),
              (utilities[_DETECTORS].max(axis=1), "Best detector", "D", PURPLE)]
    for (values, label, mark, color), dy in zip(groups, [0.18, 0.06, -0.06, -0.18]):
        left.plot(values, positions + dy, marker=mark, markerfacecolor="white", color=color,
                  markeredgewidth=0.8, markersize=4, linestyle="none", label=label)
    left.axvline(0, lw=0.75, color="#73808A", zorder=1)
    left.axhline(1.0, lw=0.5, color=_GRID)
    for y, text in [(11.28, "Strict-4"), (6.57, "Offline-5")]:
        left.text(0.02, y, text, transform=left.get_yaxis_transform(), va="center",
                  fontsize=8, color="#414B54", fontstyle="italic")
    names = ["LEMMA-RCA" if f == "LEMMA" else f for f in utilities.index]
    left.set(yticks=positions, yticklabels=names, ylim=(-0.29, 11.82), xlim=(-0.12, 0.35),
             xticks=[-0.1, 0, 0.1, 0.2, 0.3], xlabel=r"Two-cost utility $U_3$")
    right.axhline(0, lw=0.8, color="#73808A", zorder=1)
    comparisons = [(0.5, False, BLUE, "o", "-"), (1.0, False, PURPLE, "s", "-"),
                   (0.5, True, ORANGE, "^", "--"), (1.0, True, GREEN, "D", "--")]
    for price, compare_hg, color, mark, ls in comparisons:
        active = grid[np.isclose(grid["lambda"], price)]
        full = active[active.method == "Full"].set_index("mu").sort_index()
        hg = active[active.method == "H&G"].set_index("mu").reindex(full.index)
        margin = full.U - hg.U if compare_hg else full.minus_best_external
        comparator = r"$H \wedge G$" if compare_hg else "External"
        right.plot(full.index, margin, ls=ls, lw=1.25, marker=mark, ms=3.7,
                   mfc="white", mew=0.8, color=color, label=fr"{comparator}, $\lambda={price:g}$")
    right.set(xlim=(-0.025, 1.025), xticks=np.arange(0, 1.01, 0.2),
              ylim=(-0.015, 0.0515), yticks=[-0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.05],
              ylabel=r"Utility margin $\Delta U_3$", xlabel=r"Wrong-display cost $\mu$")
    _legend(left, 2)
    _legend(right, 2)
    fig.savefig(out, facecolor="white", bbox_inches=None)
    plt.close(fig)


def draw_rules(here, out):
    ablation = pd.read_csv(here / "revised_10rule_ablation.csv")
    ablation = ablation[np.isclose(ablation.lam, 0.5) & np.isclose(ablation.mu, 0.5)]
    rules = ["G-only", "H&L", "AND", "H-only", "H&(G|L)", "H&G", "OR", "L-only", "G&L", "Full"]
    labels = ["G only", r"$H \wedge L$", "AND (3 of 3)", "H only", r"$H \wedge (G \vee L)$",
              r"$H \wedge G$", "OR (1 of 3)", "L only", r"$G \wedge L$", "Full (2 of 3)"]
    utility = ablation.pivot(index="rule", columns="protocol", values="U").loc[rules]
    metrics = pd.read_csv(here / "revised_general_metrics_family.csv")
    metrics = metrics[metrics.protocol == "fixed_alpha_0.0525"]
    families = ["WADI", "DejaVu", "SWaT", "RCAEval", "Nezha", "PetShop", "LEMMA", "Eadro", "GAIA"]
    measures = ["JDR", "FPR", "WFR"]
    full = metrics[metrics.method == "Full"].set_index("family").loc[families, measures]
    hg = metrics[metrics.method == "H&G"].set_index("family").loc[families, measures]
    change = 100.0 * (full - hg)
    change.loc["Macro-9"] = change.mean()
    change = change.loc[["Macro-9", *families]]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.10))
    fig.subplots_adjust(left=0.112, right=0.986, bottom=0.15, top=0.80, wspace=0.41)
    _axes(left, "x")
    _axes(right, "x")
    left.set_title("(a) Ten-rule ablation", y=1.21, pad=0, fontsize=9, fontweight="normal")
    right.set_title("(b) Local vote increment", y=1.21, pad=0, fontsize=9, fontweight="normal")
    y = np.arange(10)
    left.barh(y+0.165, utility.leave_one_family, height=0.305, color=BLUE, label="LOFO")
    left.barh(y-0.165, utility.own_envelope, height=0.305, color="#D5E2EF",
              hatch="//", linewidth=0.48, edgecolor=BLUE, label="Own-envelope")
    left.set(yticks=y, yticklabels=labels, ylim=(-0.59, 9.59), xlim=(0, 0.118),
             xticks=[0, 0.03, 0.06, 0.09], xlabel=r"Nine-family macro utility $U_3$")
    for key, label, color, dy in [("JDR", r"$\Delta$JDR@3", BLUE, 0.235),
                                   ("FPR", r"$\Delta$FPR$_N$", ORANGE, 0),
                                   ("WFR", r"$\Delta$WFR@3", _OCHRE, -0.235)]:
        right.barh(y+dy, change[key], height=0.22, color=color, label=label)
    right.axhline(0.52, lw=0.65, color=_GRID)
    names = ["LEMMA-RCA" if f == "LEMMA" else f for f in change.index]
    right.set(yticks=y, yticklabels=names, ylim=(-0.59, 9.59), xlim=(0, 12.2),
              xticks=[0, 3, 6, 9, 12], xlabel="Rate change (percentage points)")
    _legend(left, 2, 1.055)
    _legend(right, 3, 1.055)
    fig.savefig(out, facecolor="white", bbox_inches=None)
    plt.close(fig)


def draw_reliability(here, out):
    with (here / "revised_general_metrics_macro.csv").open(newline="", encoding="utf-8-sig") as inp:
        metrics = {row["method"]: row for row in csv.DictReader(inp)
                   if row["protocol"] == "leave_one_family"
                   and float(row["lam"]) == 0.5 and float(row["mu"]) == 0.5}
    cal_dir = here / "followup_validation" / "calibration"
    rev = pd.read_csv(cal_dir / "ranking_reversal_summary.csv")
    did = pd.read_csv(cal_dir / "source_effects_and_did.csv")
    cells = ["SS", "SL", "LS", "LL"]
    rsub = rev[
        (rev["comparison_group"] == "primary_matched_100|RARE_Full_W1_vs_MTGFlow_MatchedFIT")
        & (rev["policy"] == "transferred_8family_alpha")
        & (rev["mu_price"] == 0.5)
        & (rev["lambda_price"].isin([0.5, 1.0]))
    ].copy()
    dsub = did[
        (did["panel"] == "primary_matched_100")
        & (did["rare_warmup"] == "W1_native")
        & (did["mu_price"] == 0.5)
        & (did["lambda_price"].isin([0.5, 1.0]))
        & (did["contrast_type"] == "per_cell_RARE_minus_MTGFlow")
    ].copy()
    assert len(rsub) == 8 and len(dsub) == 8
    lookup = {(row["cell"], float(row["lambda_price"])): (float(row["RARE_U"]), float(row["MTGFlow_U"]))
              for _, row in rsub.iterrows()}
    ci_lookup = {(row["contrast_name"], float(row["lambda_price"])): (float(row["ci95_low"]), float(row["ci95_high"]))
                 for _, row in dsub.iterrows()}
    for c in cells:
        for lam in (0.5, 1.0):
            ru, mu_val = lookup[(c, lam)]
            assert ru > mu_val

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.86), gridspec_kw={"width_ratios": [1.06, 1.04]})
    fig.subplots_adjust(left=.080, right=.985, bottom=.325, top=.885, wspace=.31)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="both", color="#E1E4E8", linewidth=.45)
        ax.tick_params(labelsize=8, length=2.6)
    a.set_title("(a) Held-out display reliability", fontweight="normal", fontsize=9)
    b.set_title("(b) Matched-budget RE1-OB factorial", fontweight="normal", fontsize=9)
    a.set(xlim=(-1, 31), ylim=(36, 76), xticks=range(0, 31, 5), yticks=[40, 50, 60, 70])
    a.set_xlabel("Normal false-positive rate (%)", fontsize=8.5)
    a.set_ylabel("Top-3 display precision (%)", fontsize=8.5)
    # Keep the published ten point-bearing policies; the unfiltered policy falls outside the FPR axis.
    display = [
        ("Full", "Full", BLUE, "o", -4, 4, "right"),
        ("H&G", r"$H\wedge G$", ORANGE, "s", -4, 0, "right"),
        ("TranAD", "TranAD", PURPLE, "D", 0, -9, "center"),
        ("CUSUM", "CUSUM", GREEN, "^", 4, 0, "left"),
        ("Domain-BOCPD", "BOCPD", PURPLE, "D", 3, 5, "left"),
        ("D3R", "D3R", PURPLE, "D", 2, 5, "left"),
        ("MTGFlow", "MTGFlow", PURPLE, "D", 0, -8, "center"),
        ("SPRT", "SPRT", GREEN, "^", 4, 2, "left"),
        ("Split-conformal", "Split-conf.", GREEN, "^", -3, -5, "right"),
        ("ACI", "ACI", GREEN, "^", 4, 3, "left"),
    ]
    for method, label, color, marker, dx, dy, ha in display:
        x, y = (100 * float(metrics[method][key]) for key in ("FPR", "DP"))
        a.plot(x, y, marker=marker, markersize=4.6 if method == "Full" else 4,
               color=color, linestyle="none", zorder=4)
        a.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8,
                   ha=ha, va="center", color="#252A2F")
    af_dp = 100 * float(metrics["Always-Fire"]["DP"])
    assert float(metrics["Always-Fire"]["FPR"]) == 1.0
    a.axhline(af_dp, color=GREY, linewidth=.8, linestyle=(0, (4, 2)), zorder=1)
    a.annotate("Always-Fire (100% FPR)", (.985, af_dp), xycoords=("axes fraction", "data"),
               xytext=(0, 2.2), textcoords="offset points", ha="right", va="bottom", fontsize=7.7, color=GREY)

    xs = np.array([0.0, 1.0, 2.35, 3.35])
    b.grid(axis="x", visible=False)
    b.axhline(0.0, color="#6B7480", linewidth=0.8, linestyle=":", zorder=1)
    b.axvline(1.675, color="#CBD3DC", linewidth=0.85, linestyle="--", zorder=1)
    b.set(xlim=(-0.45, 3.80), ylim=(-0.22, 0.33), yticks=[-0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
    b.set_xticks(xs)
    b.set_xticklabels(["SS\n(Sh. CAL)", "SL\n(Loc. CAL)", "LS\n(Sh. CAL)", "LL\n(Loc. CAL)"], fontsize=7.6)
    b.set_xlabel("Matched history cell (FIT / CAL)", fontsize=8.5, labelpad=3)
    b.set_ylabel(r"Transferred utility $U_3$ ($\mu=0.5$)", fontsize=8.5)
    b.text(0.50, 0.312, "Shared FIT", ha="center", va="top", fontsize=7.8, color="#3E4752")
    b.text(2.85, 0.312, "Local FIT", ha="center", va="top", fontsize=7.8, color="#3E4752")

    # Plot Shared-FIT pair (SS -> SL) and Local-FIT pair (LS -> LL) separately as a 2x2 factorial interaction plot.
    handles = []
    style_specs = [
        ("RARE", 0.5, BLUE, "-", "o", BLUE, 1.55, 5.0, r"RARE Full ($\lambda=0.5$)"),
        ("RARE", 1.0, BLUE, "--", "o", "white", 1.25, 4.7, r"RARE Full ($\lambda=1.0$)"),
        ("MTG", 0.5, ORANGE, "-", "D", ORANGE, 1.45, 4.6, r"MTGFlow ($\lambda=0.5$)"),
        ("MTG", 1.0, ORANGE, "--", "D", "white", 1.20, 4.3, r"MTGFlow ($\lambda=1.0$)"),
    ]
    for who, lam, color, ls, marker, mfc, lw, ms, label in style_specs:
        vals = [lookup[(c, lam)][0 if who == "RARE" else 1] for c in cells]
        h = b.plot(xs[:2], vals[:2], color=color, linestyle=ls, linewidth=lw,
                   marker=marker, markersize=ms, markerfacecolor=mfc, markeredgecolor=color,
                   markeredgewidth=1.15, zorder=5 if who == "RARE" else 4, label=label)[0]
        b.plot(xs[2:], vals[2:], color=color, linestyle=ls, linewidth=lw,
               marker=marker, markersize=ms, markerfacecolor=mfc, markeredgecolor=color,
               markeredgewidth=1.15, zorder=5 if who == "RARE" else 4)
        handles.append(h)

    for idx, c in enumerate(cells):
        both_pos = all(ci_lookup[(c, lam)][0] > 0.0 for lam in (0.5, 1.0))
        if both_pos:
            top_y = max(lookup[(c, 0.5)][0], lookup[(c, 1.0)][0])
            b.text(xs[idx], top_y + 0.011, "*", ha="center", va="bottom",
                   fontsize=10.0, fontweight="bold", color=BLUE, zorder=6)

    fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(.52, .016),
               bbox_transform=fig.transFigure, frameon=False, fontsize=7.6,
               columnspacing=1.25, handlelength=2.1, handletextpad=0.45)
    fig.savefig(out, bbox_inches=None, dpi=450)
    plt.close(fig)


def draw_geometry(here, out):
    """Show empirical FPR–JDR paths at common nominal levels, with a lower-FPR detail."""
    from hashlib import sha256
    from zipfile import ZipFile

    archive = here / "additional_review_work/r1_package/RARE_IST_R1_Replication_Package_20261204.zip"
    table = "data/frozen_curves/primary_9family_11method_curves.csv"
    with ZipFile(archive) as z:
        root = archive.stem + "/"
        raw = z.read(root + table)
        hashes = pd.read_csv(z.open(root + "data/provenance/package_input_sha256.csv"))
        assert sha256(raw).hexdigest() == hashes.set_index("relative_path").loc[table, "sha256"]
    curves = pd.read_csv(BytesIO(raw), dtype={"seed": str})
    methods = [
        ("Full", "RARE Full", "#1F5AA6", "-", "o"),
        ("TranAD", "TranAD", "#C55A11", "--", "s"),
        ("Domain-BOCPD", "Domain-BOCPD", "#5B6573", ":", "^"),
        ("MTGFlow", "MTGFlow", "#168A70", "-.", "D"),
        ("D3R", "D3R", "#A45B8C", (0, (3, 1.8, 1, 1.8)), "v"),
    ]
    curves = curves[curves["method"].isin([m[0] for m in methods])]
    assert not curves.duplicated(["family", "method", "seed", "alpha"]).any()
    families = {"RCAEval", "WADI", "SWaT", "Nezha", "PetShop", "Eadro", "DejaVu", "LEMMA", "GAIA"}
    assert set(curves.family) == families
    alpha = np.sort(curves.alpha.unique())
    assert len(alpha) == 24 and np.allclose(alpha[[0, -1]], [.002, .30])
    assert curves.groupby(["family", "method", "seed"]).size().eq(24).all()
    assert curves.groupby(["method", "seed", "alpha"]).family.nunique().eq(9).all()
    assert set(curves.loc[curves.method == "Full", "seed"]) == {"42", "43", "44"}
    assert set(curves.loc[curves.method != "Full", "seed"]) == {"fixed"}
    # Equal seed weights within each family, then equal weights across the nine families.
    rates = ["FPR", "JDR"]
    within_family = curves.groupby(["family", "method", "alpha"])[rates].mean()
    macro = within_family.groupby(["method", "alpha"])[rates].mean() * 100
    seed_paths = (curves[curves.method == "Full"].groupby(["seed", "alpha"])[rates].mean() * 100)
    np.testing.assert_allclose(seed_paths.groupby("alpha").mean(), macro.loc["Full"], atol=1e-12)
    assert macro.notna().all().all() and macro.ge(0).all().all() and macro.le(100).all().all()

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.52))
    fig.subplots_adjust(left=.088, right=.982, top=.754, bottom=.19, wspace=.26)
    for ax in axes:
        for _, path in seed_paths.groupby(level="seed"):
            ax.plot(path.FPR, path.JDR, color="#8CAEDE", linewidth=.68, alpha=.85, zorder=2)
        for name, label, color, style, marker in methods:
            path = macro.loc[name]
            ax.plot(path.FPR, path.JDR, color=color, linestyle=style, marker=marker,
                    linewidth=1.5 if name == "Full" else 1.05, markersize=2.9,
                    markerfacecolor=color if name == "Full" else "white", markeredgewidth=.62,
                    markevery=3, label=label, zorder=5 if name == "Full" else 3)
        ax.set_xlabel("Normal false-positive rate (%)")
        ax.grid(True, color="#D8DEE6", alpha=.58, linewidth=.45)
    axes[0].set(xlim=(0, 70), ylim=(0, 40), xticks=range(0, 71, 10),
                yticks=range(0, 41, 10), ylabel="Joint diagnosis rate at Top-3 (%)",
                title="(a) Full operating range")
    axes[1].set(xlim=(0, 15), ylim=(0, 26.5), xticks=[0, 3, 6, 9, 12, 15],
                yticks=[0, 5, 10, 15, 20, 25], title="(b) Low false-positive region")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5,
               bbox_to_anchor=(.53, .997), handlelength=2.5, columnspacing=1.6)
    fig.savefig(out, format="pdf")
    plt.close(fig)


def draw_paired(here, out, *, pair_protocol="leave_one_family"):
    """Plot two primary prices at fixed wrong-display cost across the nine families."""
    if pair_protocol not in {"leave_one_family", "own_envelope"}:
        raise ValueError(f"Unexpected protocol: {pair_protocol}")

    rows = pd.read_csv(here / "revised_per_family_matrix.csv")
    rows = rows.loc[rows.mu.eq(.5) & rows.lam.isin([.5, 1.])]
    utility = rows.pivot(index=["protocol", "lam", "family"], columns="method", values="U")
    stats = pd.read_csv(here.parent / "scorecard_audit_20261203" / "stats_pairs.csv")
    stats = stats.loc[stats.panel.eq("revised") & stats.protocol.eq(pair_protocol)
                      & stats.mu.eq(.5) & stats.lambda_price.isin([.5, 1.])]
    methods = ["TranAD", "Domain-BOCPD", "MTGFlow", "D3R", "ACI", "CUSUM", "Split-conformal", "SPRT"]
    families = ["RCAEval", "WADI", "SWaT", "Nezha", "PetShop", "Eadro", "DejaVu", "LEMMA", "GAIA"]
    assert len(stats) == 16 and stats.n_families.eq(len(families)).all()
    assert (stats.holm_p_16 >= .05).all()

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.85))
    fig.subplots_adjust(left=.14, right=.981, top=.78, bottom=.19, wspace=.42)
    for ax in (a, b):
        ax.grid(False)
        ax.grid(axis="x", color="#D8DEE6", linewidth=.48)
        ax.axvline(0, lw=.72, color="#68717D", zorder=1)
        ax.tick_params(axis="y", length=0, pad=3)
    positions = [(0.5, "#1F5AA6", "o", -.15), (1., "#C55A11", "s", .15)]
    for price, color, marker, offset in positions:
        block = stats.loc[stats.lambda_price.eq(price)].set_index("baseline").loc[methods]
        paired = utility.loc[(pair_protocol, price)].loc[families]
        margin = paired.Full.to_numpy()[:, None] - paired[methods].to_numpy()
        np.testing.assert_allclose(margin.mean(axis=0), block.mean_delta, atol=1e-12, rtol=0)
        x = block.mean_delta.to_numpy()
        lo = block.marginal_pct_bootstrap_low.to_numpy()
        hi = block.marginal_pct_bootstrap_high.to_numpy()
        assert np.all(lo <= x) and np.all(x <= hi)
        fill = color if marker == "o" else "white"
        a.errorbar(x, np.arange(len(methods)) + offset, xerr=[x-lo, hi-x],
                   fmt=marker, mfc=fill, ms=4, mew=.85, lw=.85,
                   color=color, capsize=1.7, label=fr"$\lambda={price:g}$")

        held_out = utility.loc[("leave_one_family", price)].loc[families]
        best = held_out[methods].mean().idxmax()
        expected = "CUSUM" if price == .5 else "Split-conformal"
        assert best == expected
        differences = held_out.Full - held_out[best]
        b.plot(differences, np.arange(len(families)) + offset, ls="none",
               marker=marker, color=color, mfc=fill, ms=4, mew=.85)

    protocol = "LOFO" if pair_protocol == "leave_one_family" else "own-envelope"
    a.set_title(f"(a) Paired {protocol} effects", fontsize=9)
    b.set_title("(b) Held-out family effects", fontsize=9)
    a.set_yticks(np.arange(len(methods)), methods, fontsize=8)
    b.set_yticks(np.arange(len(families)),
                 ["LEMMA-RCA" if name == "LEMMA" else name for name in families], fontsize=8)
    a.set_ylim(7.55, -.55)
    b.set_ylim(8.55, -.55)
    a.set_xlabel(r"Mean $U_3$ difference (Full $-$ baseline)")
    b.set_xlabel(r"$U_3$ difference (Full $-$ macro-best baseline)")
    a.locator_params(axis="x", nbins=5)
    b.locator_params(axis="x", nbins=6)
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=2,
               bbox_to_anchor=(.53, 1.015), columnspacing=1.6, handlelength=1.5)
    fig.savefig(out)
    plt.close(fig)


def draw_trace(here, out):
    """Render a deterministic primary-clock trace without selecting events by their outcomes."""
    import json
    from hashlib import sha256

    d8 = here.parents[1] / "04_clean_protocol_experiments/D8_offline_replay_20261203"
    root = d8 / "three_gates/runs/GAIA/July_10_services/baro"
    ad = d8 / "ad_rca"
    def verified(path, digest):
        assert sha256(path.read_bytes()).hexdigest() == digest, path
        return path

    rows = pd.read_csv(here / "revised_software_transfer_folds.csv")
    fold = rows[(rows.replay == "00_Revised_Baseline") & (rows.source_count == 8)
                & (rows.target == "GAIA") & (rows.method == "Full")
                & (rows["lambda"] == .5) & (rows.mu == .5)]
    assert len(fold) == 1 and "GAIA" not in fold.sources.item().split("|")
    level = fold.alpha.item()
    np.testing.assert_allclose(level, .0339621066, atol=1e-12, rtol=0)

    info = json.loads((root / "INPUT.json").read_bytes())
    assert (info["family"], info["group"], info["view"]) == ("GAIA", "July_10_services", "baro")
    with np.load(verified(root / "truth.npz", info["files"]["truth.npz"])) as truth:
        ts, row, event, hit = [truth[k] for k in ("source_ts", "source_row", "E", "hit")]
    with np.load(verified(root / "signals.npz", info["files"]["signals.npz"])) as signals:
        offset = int(signals["b"])
        recording = signals["recording"][offset:]
        np.testing.assert_array_equal(ts, signals["source_ts"][offset:])
        np.testing.assert_array_equal(row, signals["source_row"][offset:])
    receipt = json.loads((root / "42/DONE.json").read_bytes())
    assert receipt["status"] == "PASS" and receipt["seed"] == 42
    assert receipt["signal_sha256"] == info["files"]["signals.npz"]
    with np.load(verified(root / "42/votes.npz", receipt["votes_sha256"])) as votes:
        np.testing.assert_array_equal(ts, votes["source_ts"])
        np.testing.assert_array_equal(row, votes["source_row"])
        alphas = votes["alpha"]
        chosen = np.flatnonzero(np.isclose(alphas, level, atol=1e-12, rtol=0)).item()
        h, g, l, full = [votes[k][chosen] for k in ("H", "G", "L", "full")]
        np.testing.assert_array_equal(full, (h & g) | (h & l) | (g & l))

    # Reproduce the COMMON_VALID join in D8's evaluate.replayed, including exact gate recoveries.
    key = "GAIA/July_10_services/baro/42"
    canonical = ad / "canonical_actions" / key
    use_exact = (canonical / "CHECK.json").exists() and json.loads((canonical / "CHECK.json").read_bytes())["used"] == "exact"
    gate = canonical if use_exact else ad / "gate_runs" / key
    folders = [gate, *(ad / "ad_runs/GAIA/July_10_services" / m for m in ("TranAD", "Domain-BOCPD", "MTGFlow", "D3R"))]
    valid = np.ones(len(ts), dtype=bool)
    for folder in folders:
        receipt = json.loads((folder / "DONE.json").read_bytes())
        assert receipt["status"] == "PASS"
        with np.load(verified(folder / "actions.npz", receipt["actions_sha256"])) as actions:
            for k, expected in (("source_ts", ts), ("source_row", row), ("alpha", alphas)):
                np.testing.assert_array_equal(actions[k], expected)
            valid &= actions["valid"]

    # A complete run has observed non-event neighbours and stays in one contiguous recording.
    starts = np.flatnonzero(~event[:-1] & event[1:]) + 1
    ends = np.flatnonzero(event[:-1] & ~event[1:]) + 1
    runs = []
    for start in starts:
        end = ends[ends > start]
        if not len(end):
            break
        stop = end[0]
        span = slice(start - 1, stop + 1)
        if (np.all(recording[span] == recording[start]) and np.all(np.diff(ts[span]) == 30)
                and np.all(np.diff(row[span]) == 1)):
            runs.append((int(start), int(stop)))
        if len(runs) == 3:
            break
    assert runs == [(8, 28), (146, 166), (281, 301)]
    assert all(valid[a:b].all() for a, b in runs)
    counters = [(full[a:b].sum(), (full[a:b] & hit[a:b]).sum()) for a, b in runs]
    assert counters == [(0, 0), (7, 0), (20, 20)]

    fig, axes = plt.subplots(1, 3, figsize=(6.3, 1.64), sharey=True)
    fig.subplots_adjust(left=.11, right=.987, bottom=.27, top=.82, wspace=.11)
    row_labels = ["Historical", "Global", "Local", "Full fires", "Top-3 hit"]
    colors = ["#6B8297", "#6B8297", "#6B8297", "#1F5AA6", "#168A70"]
    y = [0, 1, 2, 3.28, 4.28]
    for i, (ax, (start, stop)) in enumerate(zip(axes, runs)):
        size = stop - start
        ax.grid(False)
        for yi, values, color in zip(y, [h, g, l, full, hit], colors):
            active = values[start:stop]
            edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
            spans = [(a - .5, b - a) for a, b in edges.reshape(-1, 2)]
            ax.broken_barh([(-.5, size)], (yi-.35, .70), facecolors="#EEF1F4", linewidth=0)
            ax.broken_barh(spans, (yi-.35, .70), facecolors=color, linewidth=0)
        for side in ("top", "left", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_linewidth(.45)
        ax.set(xlim=(-.5, size-.5), ylim=(4.85, -.56), xticks=[0, 5, 10, 15, 19],
               yticks=y, yticklabels=row_labels)
        ax.tick_params(axis="y", length=0, labelsize=8, pad=2.5)
        ax.tick_params(axis="x", length=2, labelsize=7.4, pad=2)
        ax.set_title(["(a) First interval", "(b) Second interval", "(c) Third interval"][i],
                     fontsize=8.7, fontweight="normal", pad=2.7)
    fig.supxlabel("Step from fault onset (30 s per step)", x=.55, y=.025, fontsize=8.1)
    fig.savefig(out)
    plt.close(fig)


def draw_geometry_and_cost(here, out):
    """Stack the two same-width vector rows without rasterizing lines or text."""
    from pypdf import PdfReader, PdfWriter, Transformation
    rows = []
    for draw in (draw_geometry, draw_cost):
        buffer = BytesIO()
        draw(here, buffer)
        buffer.seek(0)
        rows.append(PdfReader(buffer).pages[0])
    width = float(rows[0].mediabox.width)
    assert abs(width - float(rows[1].mediabox.width)) < 0.02
    heights = [float(row.mediabox.height) for row in rows]
    writer = PdfWriter()
    page = writer.add_blank_page(width=width, height=sum(heights))
    page.merge_transformed_page(rows[0], Transformation().translate(0, heights[1]))
    page.merge_page(rows[1])
    with open(out, "wb") as output:
        writer.write(output)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    configure()
    for name, draw in (
        ("Figure_03_operating_geometry_and_cost", draw_geometry_and_cost),
        ("Figure_04_paired_and_heldout", draw_paired),
        ("Figure_04_family_heterogeneity", draw_family),
        ("Figure_06_reliability_calibration", draw_reliability),
        ("Figure_07_outcome_horizons", draw_outcomes),
        ("Figure_05_ablation_local", draw_rules),
        ("Figure_07_runtime_scaling", draw_runtime),
        ("Figure_S01_gaia_vote_trace", draw_trace),
    ):
        draw(args.data_dir, args.out_dir / (name + ".pdf"))
    write_outcome_table(args.data_dir, args.out_dir / "table_s16_companion_outcomes.tex")


if __name__ == "__main__":
    main()
