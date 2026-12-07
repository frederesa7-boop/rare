"""Reconstruct Figure 7 and Supplementary Table S16 from the two released curve CSVs."""
import argparse
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS = [
    "Full", "TranAD", "Domain-BOCPD", "MTGFlow", "D3R",
    "ACI", "CUSUM", "Split-conformal", "SPRT",
]
OUTCOME_SPECS = [
    ("Active Top-1", "JDR1", "WFR1", False),
    ("Active Top-3", "JDR", "WFR", False),
    ("Fault steps", "JDR", "WFR", True),
    ("First 5 steps", "EDR3_H5", "EWR3_H5", True),
    ("First 10 steps", "EDR3_H10", "EWR3_H10", True),
    ("First 20 steps", "EDR3_H20", "EWR3_H20", True),
    ("Entire event", "EDR3", "EWR3", True),
]
LOFO_SPECS = [
    ("Active Top-1", "JDR1", "WFR1"),
    ("Active Top-3", "JDR", "WFR"),
    ("First 5 steps", "EDR3_H5", "EWR3_H5"),
    ("First 10 steps", "EDR3_H10", "EWR3_H10"),
    ("First 20 steps", "EDR3_H20", "EWR3_H20"),
    ("Entire event", "EDR3", "EWR3"),
]
MU_GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


def load_merged_curves(here):
    """Load and validate the 3,672-row event and strict Top-1 operating curves."""
    curves = pd.read_csv(here / "revised_companion_event_curves.csv", dtype={"seed": str})
    exact = pd.read_csv(here / "revised_top1_operating_curves.csv", dtype={"seed": str})
    keys = ["family", "method", "seed", "alpha"]
    merged = curves.merge(exact, on=keys, validate="one_to_one", suffixes=("", "_exact"))
    assert len(merged) == len(curves) == len(exact) == 3672
    assert merged.groupby(["family", "method", "seed"]).size().eq(24).all()
    np.testing.assert_allclose(merged["JDR"], merged["JDR3"], rtol=0, atol=2e-12)
    np.testing.assert_allclose(merged["FPR"], merged["FPR_exact"], rtol=0, atol=2e-12)
    merged["WFR1"] = merged["WFR"] + merged["JDR3"] - merged["JDR1"]
    assert (merged["WFR1"] >= -1e-12).all() and (merged["JDR1"] <= merged["JDR3"] + 1e-12).all()
    return merged


def own_envelope_scores(merged, mu):
    """Equal-family within-family envelope utility at lam in {0.5, 1.0} and fixed mu."""
    rows = []
    for price in (0.5, 1.0):
        for outcome, ben, pen, clip0 in OUTCOME_SPECS:
            active = merged[ben] - price * merged["FPR"] - mu * merged[pen]
            env = active.groupby([merged["family"], merged["method"], merged["seed"]]).max()
            if clip0:
                env = env.clip(lower=0.0)
            fam = env.groupby(level=["family", "method"]).mean()
            assert fam.groupby("method").size().eq(9).all()
            macro = fam.groupby("method").mean()
            rows.extend((price, outcome, method, float(val)) for method, val in macro.items())
    df = pd.DataFrame(rows, columns=["price", "outcome", "method", "value"])
    assert len(df) == 7 * 9 * 2 and not df.duplicated(["price", "outcome", "method"]).any()
    return df


def lofo_active_scores(merged, mu):
    """Equal-family held-out LOFO utility on the active 24-level grid at lam in {0.5, 1.0}."""
    families = sorted(merged["family"].unique())
    rows = []
    for price in (0.5, 1.0):
        for outcome, ben, pen in LOFO_SPECS:
            for method, sub in merged.groupby("method"):
                seeds = sorted(sub["seed"].unique())
                levels = sorted(sub["alpha"].unique())
                idx = pd.MultiIndex.from_product(
                    [families, seeds, levels], names=["family", "seed", "alpha"]
                )
                arr = sub.set_index(["family", "seed", "alpha"]).reindex(idx)[
                    [ben, "FPR", pen]
                ].to_numpy().reshape(9, len(seeds), 24, 3)
                util = arr[..., 0] - price * arr[..., 1] - mu * arr[..., 2]
                fold_vals = []
                for fold in range(9):
                    donors = np.arange(9) != fold
                    train = util[donors].mean(axis=1).mean(axis=0)
                    normal = arr[donors, :, :, 1].mean(axis=1).mean(axis=0)
                    tied = np.flatnonzero(train >= train.max() - 1e-12)
                    chosen = tied[np.argmin(normal[tied])]
                    fold_vals.append(float(util[fold, :, chosen].mean()))
                rows.append((price, outcome, method, float(np.mean(fold_vals))))
    df = pd.DataFrame(rows, columns=["price", "outcome", "method", "value"])
    assert len(df) == 6 * 9 * 2 and not df.duplicated(["price", "outcome", "method"]).any()
    return df


def strict_top1_grid_and_summary(merged):
    """Compute the 16-cost strict Top-1 grid and 14-positive-mu post-hoc paired summary."""
    families = sorted(merged["family"].unique())
    fam_rows = []
    for method, sub in merged.groupby("method"):
        seeds = sorted(sub["seed"].unique())
        levels = sorted(sub["alpha"].unique())
        idx = pd.MultiIndex.from_product(
            [families, seeds, levels], names=["family", "seed", "alpha"]
        )
        arr = sub.set_index(["family", "seed", "alpha"]).reindex(idx)[
            ["JDR1", "FPR", "WFR1"]
        ].to_numpy().reshape(9, len(seeds), 24, 3)
        for lam in (0.5, 1.0):
            for mu in MU_GRID:
                util = arr[..., 0] - lam * arr[..., 1] - mu * arr[..., 2]
                for fold in range(9):
                    donors = np.arange(9) != fold
                    train = util[donors].mean(axis=1).mean(axis=0)
                    normal = arr[donors, :, :, 1].mean(axis=1).mean(axis=0)
                    tied = np.flatnonzero(train >= train.max() - 1e-12)
                    chosen = tied[np.argmin(normal[tied])]
                    fam_rows.append(("leave_one_family", lam, mu, method, families[fold], float(util[fold, :, chosen].mean())))
                    fam_rows.append(("own_envelope", lam, mu, method, families[fold], float(util[fold].max(axis=1).mean())))
    fam_df = pd.DataFrame(fam_rows, columns=["protocol", "lambda", "mu", "method", "family", "U1"])
    grid = fam_df.groupby(["protocol", "lambda", "mu", "method"], as_index=False)["U1"].mean()

    pos_fam = fam_df[fam_df["mu"] > 0]
    pos_grid = grid[grid["mu"] > 0]

    # Exact two-sided paired Wilcoxon signed-rank on 9 families (family-averaged over 14 positive-mu costs)
    # with protocol-level 8-comparator Holm adjustment (descriptive post-hoc check).
    mean_fam = pos_fam.groupby(["protocol", "method", "family"], as_index=False)["U1"].mean()
    paired_rows = []
    for protocol, block in mean_fam.groupby("protocol"):
        wide = block.pivot(index="family", columns="method", values="U1")
        for comp in METHODS:
            if comp == "Full":
                continue
            gap = wide["Full"] - wide[comp]
            nz = gap[gap.abs() > 1e-12]
            ranks = nz.abs().rank(method="average").to_numpy()
            obs = abs(np.dot(np.sign(nz.to_numpy()), ranks))
            signs = np.asarray(list(product([-1, 1], repeat=len(ranks))))
            pval = float(np.mean(np.abs(signs @ ranks) >= obs - 1e-12))
            paired_rows.append((
                protocol, comp, float(gap.mean()),
                int((gap > 1e-12).sum()), int((gap < -1e-12).sum()), int((gap.abs() <= 1e-12).sum()),
                pval,
            ))
    paired = pd.DataFrame(
        paired_rows, columns=["protocol", "method", "mean_gap", "wins_fam", "losses_fam", "ties_fam", "p_raw"]
    )
    for _, block in paired.groupby("protocol"):
        ordered = block["p_raw"].sort_values()
        holm = np.maximum.accumulate(ordered.to_numpy() * np.arange(len(ordered), 0, -1))
        paired.loc[ordered.index, "p_holm"] = np.minimum(1.0, holm)

    # Per-method 14-cost mean & win counts across the 14 positive-mu settings
    summary_rows = []
    for protocol in ("leave_one_family", "own_envelope"):
        sub = pos_grid[pos_grid["protocol"] == protocol]
        piv = sub.pivot(index=["lambda", "mu"], columns="method", values="U1")
        best = piv.max(axis=1)
        p_sub = paired[paired["protocol"] == protocol].set_index("method")
        for method in METHODS:
            mean_u = float(piv[method].mean())
            wins14 = int((piv[method] >= best - 1e-12).sum())
            if method == "Full":
                p_holm = np.nan
            else:
                p_holm = float(p_sub.at[method, "p_holm"])
            summary_rows.append((protocol, method, mean_u, wins14, p_holm))
    summary = pd.DataFrame(summary_rows, columns=["protocol", "method", "mean_U1_14", "wins_14", "p_holm_vs_full"])
    return grid, summary, paired


def configure_figure_style():
    matplotlib.rcParams.update({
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


def draw_outcomes(scores_two_cost, out):
    """Draw Figure 7: Two-cost (mu=0.5) step- and event-level within-family envelopes."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.95), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.175, right=0.985, bottom=0.19, top=0.79, wspace=0.14)
    order = [
        "Active Top-1", "Active Top-3",
        "Fault steps", "First 5 steps", "First 10 steps", "First 20 steps", "Entire event",
    ]
    labels = [
        "Active Top-1", "Active Top-3",
        "Fault steps (+)", "First 5 steps (+)", "First 10 steps (+)",
        "First 20 steps (+)", "Entire event (+)",
    ]
    y = np.array([0.0, 1.0, 2.58, 3.58, 4.58, 5.58, 6.58])
    for ax, price in zip(axes, [0.5, 1.0]):
        table = (
            scores_two_cost[scores_two_cost["price"] == price]
            .pivot(index="outcome", columns="method", values="value")
            .loc[order]
        )
        ext = table.drop(columns="Full")
        best_ext = ext.max(axis=1)
        ax.axvline(0.0, color="#9AA5B1", lw=0.75, ls=":", zorder=1)
        ax.hlines(y, table["Full"], best_ext, color="#8091A0", lw=0.95, zorder=2)
        for i, (_, row) in enumerate(ext.iterrows()):
            ax.scatter(
                row, np.repeat(y[i], len(row)),
                s=12, marker="|", lw=0.75, color="#8393A3",
                zorder=2, label="External values" if i == 0 else None,
            )
        ax.plot(
            table["Full"], y, ls="none", marker="o", ms=4.1, color="#1F5AA6",
            label="RARE Full", zorder=3,
        )
        ax.plot(
            best_ext, y, ls="none", marker="s", ms=5.0, mfc="none", mec="#C55A11",
            mew=1.05, label="Best external", zorder=4,
        )
        ax.set(
            yticks=y, yticklabels=labels, ylim=(7.05, -0.52),
            xlim=(-0.19, 0.31),
            xlabel=r"Two-cost utility ($\mu = 0.5$)",
        )
        ax.set_xticks([-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
        ax.set_xticklabels(["", "-0.10", "", "0", "", "0.10", "", "0.20", "", "0.30"])
        ax.set_title(fr"$\lambda = {price:g},\ \mu = 0.5$", pad=4)
        ax.grid(False)
        ax.grid(axis="x", lw=0.45, color="#D8DEE6")
        ax.axhline(1.78, color="#B8BFC7", lw=0.7)
        ax.tick_params(axis="y", length=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(
        [h[1], h[2], h[0]], [l[1], l[2], l[0]],
        loc="upper center", bbox_to_anchor=(0.56, 1.005), ncol=3,
    )
    fig.savefig(out)
    plt.close(fig)


def _fmt_panel_rows(scores_df, cols, bold_max=True):
    """Format rows for lambda = 0.5 and lambda = 1.0."""
    lines = []
    for price in (0.5, 1.0):
        grp = (
            scores_df.loc[scores_df["price"].eq(price)]
            .pivot(index="method", columns="outcome", values="value")
            .reindex(index=METHODS, columns=cols)
        )
        lines.append(
            r"\multicolumn{8}{@{}l}{\textit{Normal-firing cost $\lambda="
            + f"{price:g}" + r"$}} \\"
        )
        for method in METHODS:
            cells = []
            for col in cols:
                if col == "__DASH__":
                    cells.append("--")
                    continue
                val = grp.at[method, col]
                disp = f"{val:.4f}"
                if bold_max and abs(val - grp[col].max()) <= 1e-12:
                    cells.append(r"\textbf{" + disp + "}")
                else:
                    cells.append(disp)
            lines.append(" & ".join([method, *cells]) + r" \\")
        if price == 0.5:
            lines.append(r"\midrule")
    return lines


def write_outcome_table(own_dual, lofo_dual, own_one, top1_summary, out):
    """Write Supplementary Table S16 with two-cost (primary), LOFO, one-cost baseline, and 14-cost strict Top-1 summary."""
    own_cols = [
        "Active Top-1", "Active Top-3",
        "Fault steps", "First 5 steps", "First 10 steps", "First 20 steps", "Entire event",
    ]
    lofo_cols = [
        "Active Top-1", "Active Top-3",
        "__DASH__", "First 5 steps", "First 10 steps", "First 20 steps", "Entire event",
    ]

    # Part 1: Two-cost (mu = 0.5), Panels A (within-family envelope, Fig. 7) & B (held-out LOFO)
    lines = [
        r"\begin{table}[H]",
        r"\caption{Alternative step- and event-horizon outcomes on the nine-family panel under primary two-cost utility ($\mu=0.5$): within-family envelopes (Panel~A, plotted in main-paper Figure~7) and held-out LOFO transfer (Panel~B).}",
        r"\label{tab:s16_companion_outcomes}",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{4.8pt}",
        r"\renewcommand{\arraystretch}{1.01}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Active step utility} & \multicolumn{5}{c}{Top-3 step and event-horizon utility} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-8}",
        r"Method & Top-1 & Top-3 & Steps & $H=5$ & $H=10$ & $H=20$ & Event \\",
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textbf{Panel A: Within-family envelopes ($\mu=0.5$)}} \\",
        *_fmt_panel_rows(own_dual, own_cols),
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textbf{Panel B: Held-out LOFO transfer ($\mu=0.5$; active grid)}} \\",
        *_fmt_panel_rows(lofo_dual, lofo_cols),
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2.5pt}\raggedright\scriptsize",
        r"\emph{Note:} Event two-cost utility scores $\mathrm{EDR}_H@3(\alpha)-\lambda\,\mathrm{FPR}_{\mathcal N}(\alpha)-\mu\,\mathrm{EWR}_H@3(\alpha)$, where an event is a contiguous run of eligible fault steps. $\mathrm{EWR}_H@3$ counts the fraction of runs with a display but no correct Top-3 in the first $H$ steps (the entire run for Event). In Panel~A, each family and seed selects its best of 24 frozen levels (and Always-Hold $0$ for Steps and event columns). In Panel~B, each outcome and price selects its own active $\alpha\in\mathcal A$ by the eight-source mean (ties broken by lower $\mathrm{FPR}_{\mathcal N}$, then smaller $\alpha$; active Steps equals Active Top-3); under strict Top-1 LOFO at $\mu=0.5$, all nine active methods fall below Always-Hold ($0$). Bold marks the largest value among active methods in each column and price. Continued below for the $\mu=0$ one-cost baseline and 14-cost strict Top-1 summary.",
        r"\end{table}",
        "",
        # Part 2 (continued): One-cost baseline (mu=0) & 14-cost strict Top-1 descriptive summary
        r"\begin{table}[H]",
        r"\addtocounter{table}{-1}",
        r"\caption{(continued) One-cost baseline ($\mu=0$, Panel~C) and descriptive 14-cost strict Top-1 summary across positive $\mu$ (Panel~D).}",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\renewcommand{\arraystretch}{0.94}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Active step utility} & \multicolumn{5}{c}{Top-3 with Always-Hold available} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-8}",
        r"Method & Top-1 & Top-3 & Steps & $H=5$ & $H=10$ & $H=20$ & Event \\",
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textbf{Panel C: One-cost within-family envelopes ($\mu=0$)}} \\",
        *_fmt_panel_rows(own_one, own_cols),
        r"\bottomrule",
        r"\end{tabular}",
        "",
        r"\vspace{3pt}",
        r"\textbf{Panel D:} Descriptive post-hoc summary of active strict Top-1 utility across all 14 positive-$\mu$ settings ($\lambda\in\{0.5,1\}\times\mu\in\{0.05,\ldots,1\}$; column-index tie-breaking).\\[1.5pt]",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Held-out LOFO (14 positive-$\mu$ costs)} & \multicolumn{3}{c}{Within-family envelope (14 costs)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
        r"Method & Mean $U_1$ & Wins (/14) & Holm $p$ & Mean $U_1$ & Wins (/14) & Holm $p$ \\",
        r"\midrule",
    ]

    lofo_sum = top1_summary[top1_summary["protocol"] == "leave_one_family"].set_index("method")
    own_sum = top1_summary[top1_summary["protocol"] == "own_envelope"].set_index("method")
    best_lofo_m = lofo_sum["mean_U1_14"].max()
    best_own_m = own_sum["mean_U1_14"].max()
    for method in METHODS:
        lm = lofo_sum.at[method, "mean_U1_14"]
        lw = int(lofo_sum.at[method, "wins_14"])
        lp = lofo_sum.at[method, "p_holm_vs_full"]
        om = own_sum.at[method, "mean_U1_14"]
        ow = int(own_sum.at[method, "wins_14"])
        op = own_sum.at[method, "p_holm_vs_full"]
        lm_s = r"\textbf{" + f"{lm:+.5f}" + "}" if abs(lm - best_lofo_m) <= 1e-12 else f"{lm:+.5f}"
        om_s = r"\textbf{" + f"{om:+.5f}" + "}" if abs(om - best_own_m) <= 1e-12 else f"{om:+.5f}"
        lp_s = "--" if np.isnan(lp) else f"{lp:.4f}"
        op_s = "--" if np.isnan(op) else f"{op:.4f}"
        lines.append(f"{method} & {lm_s} & {lw}/14 & {lp_s} & {om_s} & {ow}/14 & {op_s} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2.5pt}\raggedright\scriptsize",
        r"\emph{Note:} Five clean-protocol families (RCAEval, WADI, SWaT, Eadro, PetShop) store unordered Top-3 candidate sets from \texttt{np.argpartition}; Rank-1 candidates are recovered by sorting the frozen upstream scores in descending order, breaking exact score ties by ascending original column index (matching \texttt{np.argmax} and the Table~S15 deduplication rule), while Nezha, GAIA, DejaVu, and LEMMA-RCA use natively sorted exports. Changing tie-breaking to stored cache order alters only 8 fault step$\times$views on PetShop; RARE Full still attains the highest 14-cost strict Top-1 mean utility ($+0.00323$ LOFO, $+0.02771$ own-envelope), with LOFO wins shifting from 6/14 to 7/14 (own-envelope unchanged at 8/14). In Panel~D, all 14 positive-$\mu$ settings reprice the same nine families; Holm $p$ gives protocol-level 8-comparator Holm-adjusted exact two-sided paired Wilcoxon $p$-values for Full minus each external method on family-averaged 14-cost means (none reaches $p<0.05$). Source curves and the complete strict Top-1 cost grid reside in \texttt{RARE\_R1\_outcome\_data.zip} (\texttt{revised\_companion\_event\_curves.csv}, \texttt{revised\_top1\_operating\_curves.csv}, and \texttt{strict\_top1\_grid.csv}).",
        r"\end{table}",
    ])
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    merged = load_merged_curves(args.data_dir)
    own_dual = own_envelope_scores(merged, mu=0.5)
    lofo_dual = lofo_active_scores(merged, mu=0.5)
    own_one = own_envelope_scores(merged, mu=0.0)
    top1_grid, top1_summary, top1_paired = strict_top1_grid_and_summary(merged)

    own_dual.to_csv(args.out_dir / "companion_two_cost_own_macro.csv", index=False)
    lofo_dual.to_csv(args.out_dir / "companion_two_cost_lofo_macro.csv", index=False)
    own_one.to_csv(args.out_dir / "companion_one_cost_own_macro.csv", index=False)
    top1_grid.to_csv(args.out_dir / "strict_top1_grid.csv", index=False)
    top1_summary.to_csv(args.out_dir / "strict_top1_14cost_summary.csv", index=False)
    top1_paired.to_csv(args.out_dir / "strict_top1_paired_comparisons.csv", index=False)

    write_outcome_table(
        own_dual, lofo_dual, own_one, top1_summary,
        args.out_dir / "table_s16_companion_outcomes.tex",
    )
    configure_figure_style()
    draw_outcomes(own_dual, args.out_dir / "Figure_07_outcome_horizons.pdf")


if __name__ == "__main__":
    main()
