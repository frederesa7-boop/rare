"""Render all five 30-epoch updated manuscript figures in the exact visual style of
build_manuscript_figures.py (colors, fonts, dimensions, gridlines, markers, legends)."""
from __future__ import annotations

import csv
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
FINAL = OUT.parent
if str(FINAL) not in sys.path:
    sys.path.insert(0, str(FINAL))

import build_manuscript_figures as bmf
import companion_outcomes as co

BLUE = bmf.BLUE
ORANGE = bmf.ORANGE
GREY = bmf.GREY
GREEN = bmf.GREEN
PURPLE = bmf.PURPLE
_FAMILIES = bmf._FAMILIES
_GATES = bmf._GATES
_DETECTORS = bmf._DETECTORS
_GRID = bmf._GRID


def draw_geometry_30ep(data_dir: Path, out: Path):
    curves = pd.read_csv(data_dir / "primary_9family_11method_curves_30ep.csv", dtype={"seed": str})
    methods = [
        ("Full", "RARE Full", "#1F5AA6", "-", "o"),
        ("TranAD", "TranAD", "#C55A11", "--", "s"),
        ("Domain-BOCPD", "Domain-BOCPD", "#5B6573", ":", "^"),
        ("MTGFlow", "MTGFlow", "#168A70", "-.", "D"),
        ("D3R", "D3R", "#A45B8C", (0, (3, 1.8, 1, 1.8)), "v"),
    ]
    curves = curves[curves["method"].isin([m[0] for m in methods])]
    rates = ["FPR", "JDR"]
    within_family = curves.groupby(["family", "method", "alpha"])[rates].mean()
    macro = within_family.groupby(["method", "alpha"])[rates].mean() * 100
    seed_paths = curves[curves.method == "Full"].groupby(["seed", "alpha"])[rates].mean() * 100
    np.testing.assert_allclose(seed_paths.groupby("alpha").mean(), macro.loc["Full"], atol=1e-12)

    max_fpr = float(macro["FPR"].max())
    xlim0 = 80 if max_fpr > 70 else 70
    xticks0 = range(0, xlim0 + 1, 10)
    print(f"Fig 3a max FPR = {max_fpr:.2f}% -> xlim=(0, {xlim0})", flush=True)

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
    axes[0].set(xlim=(0, xlim0), ylim=(0, 40), xticks=xticks0,
                yticks=range(0, 41, 10), ylabel="Joint diagnosis rate at Top-3 (%)",
                title="(a) Full operating range")
    axes[1].set(xlim=(0, 15), ylim=(0, 26.5), xticks=[0, 3, 6, 9, 12, 15],
                yticks=[0, 5, 10, 15, 20, 25], title="(b) Low false-positive region")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5,
               bbox_to_anchor=(.53, .997), handlelength=2.5, columnspacing=1.6)
    fig.savefig(out, format="pdf")
    plt.close(fig)


def draw_cost_30ep(data_dir: Path, out: Path):
    data = pd.read_csv(data_dir / "grid_scores_30ep.csv")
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
    vmin, vmax = 0.0, 0.0
    for ax, (protocol, title) in zip(axes, panels):
        for excluded, mu, measure, color, style, label in settings:
            rows = data[(data.excluded == excluded) & (data.mu == mu)
                        & (data.protocol == protocol)].sort_values("price")
            assert len(rows) == 61 and np.allclose(rows.price, np.linspace(0, 3, 61))
            values = rows[measure] if measure != "HG" else rows.HG - rows.external_U
            vmin = min(vmin, float(values.min()))
            vmax = max(vmax, float(values.max()))
            ax.plot(rows.price, values, color=color, ls=style, label=label,
                    lw=1.65 if measure == "full_minus_external" and excluded == "none" and mu == .5 else 1.27)
        ax.axhline(0, color="#5E6670", linewidth=.65, zorder=1)
        ax.set(title=title, xlim=(0, 3), xlabel=r"Normal-firing cost $\lambda$")
        ax.set_xticks(np.arange(0, 3.1, .5), ["0", "0.5", "1", "1.5", "2", "2.5", "3"])
    ylo = min(-.092, vmin - 0.006)
    yhi = max(.072, vmax + 0.008)
    print(f"Fig 3cd range [{vmin:.4f}, {vmax:.4f}] -> ylim=({ylo:.3f}, {yhi:.3f})", flush=True)
    for ax in axes:
        ax.set_ylim(ylo, yhi)
        ax.set_yticks([-.08, -.04, 0., .04] + ([.08] if yhi > .082 else []))
    axes[0].set_ylabel(r"Utility margin $\Delta U_3$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.53, 1.005), ncol=4, handlelength=2.65, columnspacing=1.35)
    fig.savefig(out, format="pdf")
    plt.close(fig)


def draw_paired_30ep(data_dir: Path, out: Path):
    rows = pd.read_csv(data_dir / "revised_per_family_matrix_30ep.csv")
    rows = rows.loc[rows.mu.eq(.5) & rows.lam.isin([.5, 1.])]
    utility = rows.pivot(index=["protocol", "lam", "family"], columns="method", values="U")
    stats = pd.read_csv(data_dir / "stats_pairs_30ep.csv")
    stats = stats.loc[stats.protocol.eq("leave_one_family") & stats.mu.eq(.5) & stats.lambda_price.isin([.5, 1.])]
    methods = ["TranAD", "Domain-BOCPD", "MTGFlow", "D3R", "ACI", "CUSUM", "Split-conformal", "SPRT"]
    families = ["RCAEval", "WADI", "SWaT", "Nezha", "PetShop", "Eadro", "DejaVu", "LEMMA", "GAIA"]
    assert len(stats) == 16 and (stats.holm_p_16 >= .05).all()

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
        paired = utility.loc[("leave_one_family", price)].loc[families]
        margin = paired.Full.to_numpy()[:, None] - paired[methods].to_numpy()
        np.testing.assert_allclose(margin.mean(axis=0), block.mean_delta, atol=1e-12, rtol=0)
        x = block.mean_delta.to_numpy()
        lo = block.marginal_pct_bootstrap_low.to_numpy()
        hi = block.marginal_pct_bootstrap_high.to_numpy()
        fill = color if marker == "o" else "white"
        a.errorbar(x, np.arange(len(methods)) + offset, xerr=[x - lo, hi - x],
                   fmt=marker, mfc=fill, ms=4, mew=.85, lw=.85,
                   color=color, capsize=1.7, label=fr"$\lambda={price:g}$")
        held_out = utility.loc[("leave_one_family", price)].loc[families]
        best = held_out[methods].mean().idxmax()
        expected = "CUSUM" if price == .5 else "Split-conformal"
        assert best == expected, (price, best)
        differences = held_out.Full - held_out[best]
        b.plot(differences, np.arange(len(families)) + offset, ls="none",
               marker=marker, color=color, mfc=fill, ms=4, mew=.85)
    a.set_title("(a) Paired LOFO effects", fontsize=9)
    b.set_title("(b) Held-out family effects", fontsize=9)
    a.set_yticks(np.arange(len(methods)), methods, fontsize=8)
    b.set_yticks(np.arange(len(families)), ["LEMMA-RCA" if n == "LEMMA" else n for n in families], fontsize=8)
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


def draw_family_30ep(data_dir: Path, out: Path):
    rows = pd.read_csv(data_dir / "revised_per_family_matrix_30ep.csv")
    rows = rows[(rows.protocol == "leave_one_family") & np.isclose(rows.lam, 0.5) & np.isclose(rows.mu, 0.5)]
    utilities = rows.pivot(index="family", columns="method", values="U").loc[_FAMILIES]
    utilities.loc["Macro-9"] = utilities.mean()
    grid = pd.read_csv(data_dir / "FAULT_COST_GRID_30ep.csv")
    grid = grid[grid.protocol == "leave_one_family"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.38))
    fig.subplots_adjust(left=0.118, right=0.983, bottom=0.147, top=0.765, wspace=0.40)
    bmf._axes(left, "x")
    bmf._axes(right, "y")
    left.set_title("(a) Held-out utility by family", y=1.30, fontsize=9, fontweight="normal", pad=0)
    right.set_title("(b) Held-out utility margin", y=1.30, fontsize=9, fontweight="normal", pad=0)
    positions = np.array([10.5, 9.5, 8.5, 7.5, 5.75, 4.75, 3.75, 2.75, 1.75, 0.25])
    groups = [
        (utilities["Full"], "Full", "o", BLUE),
        (utilities["H&G"], r"$H \wedge G$", "s", ORANGE),
        (utilities[_GATES].max(axis=1), "Best gate", "^", GREEN),
        (utilities[_DETECTORS].max(axis=1), "Best detector", "D", PURPLE),
    ]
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
    comparisons = [
        (0.5, False, BLUE, "o", "-"), (1.0, False, PURPLE, "s", "-"),
        (0.5, True, ORANGE, "^", "--"), (1.0, True, GREEN, "D", "--"),
    ]
    rmax = 0.05
    for price, compare_hg, color, mark, ls in comparisons:
        active = grid[np.isclose(grid["lambda"], price)]
        full = active[active.method == "Full"].set_index("mu").sort_index()
        hg = active[active.method == "H&G"].set_index("mu").reindex(full.index)
        margin = full.U - hg.U if compare_hg else full.minus_best_external
        rmax = max(rmax, float(margin.max()))
        comparator = r"$H \wedge G$" if compare_hg else "External"
        right.plot(full.index, margin, ls=ls, lw=1.25, marker=mark, ms=3.7,
                   mfc="white", mew=0.8, color=color, label=fr"{comparator}, $\lambda={price:g}$")
    yhi_r = max(0.0515, rmax + 0.008)
    yticks_r = [0, 0.02, 0.04, 0.06, 0.08] if yhi_r > 0.065 else [-0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.05]
    print(f"Fig 5b max margin = {rmax:.4f} -> ylim=(-0.015, {yhi_r:.4f})", flush=True)
    right.set(xlim=(-0.025, 1.025), xticks=np.arange(0, 1.01, 0.2),
              ylim=(-0.015, yhi_r), yticks=yticks_r,
              ylabel=r"Utility margin $\Delta U_3$", xlabel=r"Wrong-display cost $\mu$")
    bmf._legend(left, 2)
    bmf._legend(right, 2)
    fig.savefig(out, facecolor="white", bbox_inches=None)
    plt.close(fig)


def draw_reliability_30ep(data_dir: Path, out: Path):
    with (data_dir / "revised_general_metrics_macro_30ep.csv").open(newline="", encoding="utf-8-sig") as inp:
        metrics = {row["method"]: row for row in csv.DictReader(inp)
                   if row["protocol"] == "leave_one_family"
                   and float(row["lam"]) == 0.5 and float(row["mu"]) == 0.5}
    cal_dir = FINAL / "followup_validation/calibration"
    rev = pd.read_csv(cal_dir / "ranking_reversal_summary.csv")
    did = pd.read_csv(cal_dir / "source_effects_and_did.csv")
    cells = ["SS", "SL", "LS", "LL"]
    rsub = rev[
        (rev["comparison_group"] == "primary_matched_100|RARE_Full_W1_vs_MTGFlow_MatchedFIT")
        & (rev["policy"] == "transferred_8family_alpha")
        & (rev["mu_price"] == 0.5) & (rev["lambda_price"].isin([0.5, 1.0]))
    ]
    dsub = did[
        (did["panel"] == "primary_matched_100") & (did["rare_warmup"] == "W1_native")
        & (did["mu_price"] == 0.5) & (did["lambda_price"].isin([0.5, 1.0]))
        & (did["contrast_type"] == "per_cell_RARE_minus_MTGFlow")
    ]
    lookup = {(r["cell"], float(r["lambda_price"])): (float(r["RARE_U"]), float(r["MTGFlow_U"])) for _, r in rsub.iterrows()}
    ci_lookup = {(r["contrast_name"], float(r["lambda_price"])): (float(r["ci95_low"]), float(r["ci95_high"])) for _, r in dsub.iterrows()}

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.86), gridspec_kw={"width_ratios": [1.06, 1.04]})
    fig.subplots_adjust(left=.080, right=.985, bottom=.325, top=.885, wspace=.31)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="both", color="#E1E4E8", linewidth=.45)
        ax.tick_params(labelsize=8, length=2.6)
    a.set_title("(a) Held-out display reliability", fontweight="normal", fontsize=9)
    b.set_title("(b) Matched-budget RE1-OB factorial", fontweight="normal", fontsize=9)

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
    max_x = max(100 * float(metrics[m[0]]["FPR"]) for m in display)
    xlim_a = 36 if max_x > 30 else 31
    xticks_a = range(0, xlim_a, 5)
    print(f"Fig 6a points (FPR%, DP%):", [(m[0], round(100*float(metrics[m[0]]["FPR"]), 2), round(100*float(metrics[m[0]]["DP"]), 2)) for m in display], flush=True)
    a.set(xlim=(-1, xlim_a), ylim=(36, 76), xticks=xticks_a, yticks=[40, 50, 60, 70])
    a.set_xlabel("Normal false-positive rate (%)", fontsize=8.5)
    a.set_ylabel("Top-3 display precision (%)", fontsize=8.5)

    for method, label, color, marker, dx, dy, ha in display:
        x, y = (100 * float(metrics[method][key]) for key in ("FPR", "DP"))
        a.plot(x, y, marker=marker, markersize=4.6 if method == "Full" else 4,
               color=color, linestyle="none", zorder=4)
        a.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8,
                   ha=ha, va="center", color="#252A2F")
    af_dp = 100 * float(metrics["Always-Fire"]["DP"])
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
        if all(ci_lookup[(c, lam)][0] > 0.0 for lam in (0.5, 1.0)):
            top_y = max(lookup[(c, 0.5)][0], lookup[(c, 1.0)][0])
            b.text(xs[idx], top_y + 0.011, "*", ha="center", va="bottom",
                   fontsize=10.0, fontweight="bold", color=BLUE, zorder=6)
    fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(.52, .016),
               bbox_transform=fig.transFigure, frameon=False, fontsize=7.6,
               columnspacing=1.25, handlelength=2.1, handletextpad=0.45)
    fig.savefig(out, bbox_inches=None, dpi=450)
    plt.close(fig)


def draw_outcomes_30ep(data_dir: Path, out: Path):
    scores = pd.read_csv(data_dir / "companion_two_cost_own_macro_30ep.csv")
    co.configure_figure_style()
    co.draw_outcomes(scores, out)


def main():
    bmf.configure()
    fig_dir = OUT / "figures"
    fig_dir.mkdir(exist_ok=True, parents=True)
    draw_geometry_30ep(OUT, fig_dir / "fig3_top.pdf")
    draw_cost_30ep(OUT, fig_dir / "fig3_bot.pdf")
    draw_paired_30ep(OUT, fig_dir / "Figure_04_paired_and_heldout.pdf")
    draw_family_30ep(OUT, fig_dir / "Figure_04_family_heterogeneity.pdf")
    draw_reliability_30ep(OUT, fig_dir / "Figure_06_reliability_calibration.pdf")
    draw_outcomes_30ep(OUT, fig_dir / "Figure_07_outcome_horizons.pdf")
    print("[PASS] Generated all 30ep figures in", fig_dir, flush=True)


if __name__ == "__main__":
    main()
