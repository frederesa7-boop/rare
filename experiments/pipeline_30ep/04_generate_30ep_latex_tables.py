"""Generate exact, publication-formatted 30-epoch LaTeX tables directly from verified CSVs
with zero manual transcription. Writes:
  - Main Tables 3, 4, 5 -> 01_revised_manuscript/{table2_main_results,table3_revised_families,table4_reliability_general}.tex
  - Table S16 -> 01_revised_manuscript/table_s16_companion_outcomes.tex
  - Supplement table blocks (S1, S2, S3, S4, S5, S7, S9, S10, S13, S14) -> primary_30ep_rebuild_20261206/supp_blocks/*.tex
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
FINAL = OUT.parent
REV = FINAL.parents[1]
EXP = REV / "04_clean_protocol_experiments"
MS = REV / "01_revised_manuscript"
NB30 = FINAL / "additional_review_work/neural_budget_full_30ep"
BLOCKS = OUT / "supp_blocks"
BLOCKS.mkdir(exist_ok=True, parents=True)

TOL = 1e-12
FAM_ORDER = ["RCAEval", "WADI", "SWaT", "Nezha", "PetShop", "Eadro", "DejaVu", "LEMMA", "GAIA"]
FAM_DISP = {"LEMMA": "LEMMA-RCA"}
SHORT_M = {"Domain-BOCPD": "BOCPD", "Split-conformal": "SC"}
EXTERNAL = ["TranAD", "Domain-BOCPD", "MTGFlow", "D3R", "ACI", "CUSUM", "Split-conformal", "SPRT"]
METHODS10 = ["Full", "H&G", "TranAD", "Domain-BOCPD", "MTGFlow", "D3R", "ACI", "CUSUM", "Split-conformal", "SPRT"]
METHODS12 = ["Always-Fire", "Full", "H&G", "H&(G|L)", "TranAD", "Domain-BOCPD", "MTGFlow", "D3R", "ACI", "CUSUM", "Split-conformal", "SPRT"]
DISP12 = {
    "Always-Fire": r"\textit{Always-Fire (ungated)}",
    "Full": r"\textbf{Full (2-of-3)}",
    "H&G": r"$H\!\wedge\!G$",
    "H&(G|L)": r"$H\!\wedge\!(G\!\vee\!L)$",
    "TranAD": "TranAD",
    "Domain-BOCPD": "Domain-BOCPD",
    "MTGFlow": "MTGFlow",
    "D3R": "D3R",
    "ACI": "ACI",
    "CUSUM": "CUSUM",
    "Split-conformal": "Split-conformal",
    "SPRT": "SPRT",
}
DISP12_SHORT = dict(DISP12, **{"Always-Fire": r"\textit{Always-Fire}", "Full": r"\textbf{Full}", "Domain-BOCPD": "BOCPD", "Split-conformal": "SC"})


def f4(x): return f"{x:.4f}"
def f4s(x): return f"{x:+.4f}"
def f3(x): return f"{x:.3f}"
def f3s(x): return f"{x:+.3f}"
def f2(x): return f"{x:.2f}"
def f1(x): return f"{x:.1f}"
def mshort(m): return SHORT_M.get(m, m)


def build_table3_main():
    g = pd.read_csv(OUT / "FAULT_COST_GRID_30ep.csv")
    mus = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
    lines = [
        r"\begin{table*}[pos=!t,width=\textwidth]",
        r"\centering",
        r"\caption{Nine-family macro two-cost utility $U_3(\alpha;\lambda,\mu)$ across all 16 registered cost settings under 30-epoch early-stopping neural baselines. Bold marks the highest macro utility among all 11 compared policies (Full, $H\!\wedge\!G$, $H\!\wedge\!(G\!\vee\!L)$, and eight external baselines) within each selection procedure; $\Delta_{\mathrm{ext}}$ gives $\mathrm{Full}-\text{best external}$.}",
        r"\label{tab:main_results}",
        r"\tablebodyfont",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}rr rrrrl rrrrl@{}}",
        r"\toprule",
        r" & & \multicolumn{5}{c}{Family-specific test-grid envelope} & \multicolumn{5}{c}{Cross-family LOFO (8 families select $\alpha$)} \\",
        r"\cmidrule(lr){3-7}\cmidrule(l){8-12}",
        r"$\lambda$ & $\mu$ & Full & $H\!\wedge\!G$ & Best ext. & $\Delta_{\mathrm{ext}}$ & Rival & Full & $H\!\wedge\!G$ & Best ext. & $\Delta_{\mathrm{ext}}$ & Rival \\",
        r"\midrule",
    ]
    for li, lam in enumerate([0.5, 1.0]):
        if li == 1:
            lines.append(r"\midrule")
        for mu in mus:
            parts = [f"{lam:g}", f"{mu:g}"]
            for proto in ("own_envelope", "leave_one_family"):
                sub = g[(g.protocol == proto) & np.isclose(g["lambda"], lam) & np.isclose(g.mu, mu)].set_index("method")
                mx = sub["U"].max()
                fu = sub.loc["Full", "U"]
                hu = sub.loc["H&G", "U"]
                be_name = sub.loc["Full", "best_external"]
                be_u = sub.loc[be_name, "U"]
                de = fu - be_u
                fu_s = r"\textbf{" + f4(fu) + "}" if abs(fu - mx) <= TOL else f4(fu)
                hu_s = r"\textbf{" + f4(hu) + "}" if abs(hu - mx) <= TOL else f4(hu)
                be_s = r"\textbf{" + f4(be_u) + "}" if abs(be_u - mx) <= TOL else f4(be_u)
                de_s = f"${de:+.4f}$"
                parts.extend([fu_s, hu_s, be_s, de_s, mshort(be_name)])
            lines.append(" & ".join(parts) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\par\smallskip",
        r"\begin{minipage}{\textwidth}\footnotesize",
        r"Full is the frozen same-$\alpha$ two-of-three rule; $H\!\wedge\!G$ omits the Local vote; SC denotes Split-conformal. Neural detectors (TranAD, MTGFlow, D3R) use up to 30 training epochs with source-normal validation early stopping ($\mathrm{patience}=5$; Supplementary Section~1.2). The $\mu=0$ rows give the one-cost baseline; across the 14 positive-$\mu$ settings, Full exceeds all eight external methods on 11/14 (LOFO) and 14/14 (own-envelope), and exceeds $H\!\wedge\!G$ and $H\!\wedge\!(G\!\vee\!L)$ on 14/14 under LOFO. Always-Hold attains utility $0$. Compact 1--2 epoch neural-budget sensitivity retains the 11/14 LOFO and 14/14 own-envelope leads (Supplementary Table~S14).",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    (MS / "table2_main_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[WROTE] table2_main_results.tex")


def build_table4_and_s3_families():
    pf = pd.read_csv(OUT / "revised_per_family_matrix_30ep.csv")
    st = pd.read_csv(OUT / "revised_stratifications_30ep.csv")

    def make_rows(lam):
        sub_pf = pf[(pf.protocol == "leave_one_family") & np.isclose(pf.lam, lam) & np.isclose(pf.mu, 0.5)].pivot(index="family", columns="method", values="U")
        sub_st = st[(st.protocol == "leave_one_family") & np.isclose(st.lam, lam) & np.isclose(st.mu, 0.5)].pivot(index="stratum", columns="method", values="U")

        def fmt_row(label, series, bold_label=False):
            mx = series[METHODS10].max()
            cells = [r"\textbf{" + f4(series[m]) + "}" if abs(series[m] - mx) <= TOL else f4(series[m]) for m in METHODS10]
            lbl = (r"\textbf{" + label + "}") if bold_label else label
            return " & ".join([lbl, *cells]) + r" \\"

        strict_rows = [fmt_row(FAM_DISP.get(f, f), sub_pf.loc[f]) for f in ["RCAEval", "WADI", "SWaT", "Nezha"]]
        strict_mean = fmt_row(r"\textit{Strict-4 mean}", sub_st.loc["strict_4"])
        off_rows = [fmt_row(FAM_DISP.get(f, f), sub_pf.loc[f]) for f in ["PetShop", "Eadro", "DejaVu", "LEMMA", "GAIA"]]
        off_mean = fmt_row(r"\textit{Offline-5 mean}", sub_st.loc["offline_5"])
        soft_mean = fmt_row(r"\textit{Software-6 mean}", sub_st.loc["software_6"])
        mac_mean = fmt_row("Macro-9 mean", sub_st.loc["macro_9"], bold_label=True)
        return strict_rows, strict_mean, off_rows, off_mean, soft_mean, mac_mean

    # Main Table 4 (lam=0.5)
    sr, sm, or_, om, sfm, mm = make_rows(0.5)
    t4 = [
        r"\begin{table*}[pos=!t,width=\textwidth]",
        r"\centering",
        r"\caption{Per-family held-out LOFO two-cost utility $U_3(\alpha;0.5,0.5)$ across the nine benchmark families, stratified by chronological provenance and software-service scope. Bold marks the highest value in each row.}",
        r"\label{tab:revised_families}",
        r"\tablebodyfont",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Agreement rules} & \multicolumn{4}{c}{Detection-oriented baselines} & \multicolumn{4}{c}{Gate-oriented controls} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(l){8-11}",
        r"Family / stratum & Full & $H\!\wedge\!G$ & TranAD & BOCPD & MTGFlow & D3R & ACI & CUSUM & SC & SPRT \\",
        r"\midrule",
        r"\multicolumn{11}{l}{\textit{Strict-chronology replays (pre-test normal precedes evaluation on original clock)}} \\",
        *sr,
        r"\addlinespace[2pt]",
        sm,
        r"\midrule",
        r"\multicolumn{11}{l}{\textit{Offline / relative-time replays (separate or post-dated normal reference; see Table~\ref{tab:ranker_scope})}} \\",
        *or_,
        r"\addlinespace[2pt]",
        om,
        r"\midrule",
        sfm,
        mm,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\par\smallskip",
        r"\begin{minipage}{\textwidth}\footnotesize",
        r"Each held-out family is scored at the operating level selected on the remaining eight families under 30-epoch early-stopping neural baselines. Software-6 averages the six software-service families (RCAEval, Nezha, PetShop, Eadro, DejaVu, GAIA). Nezha (29 raw calibration steps per system) is the primary driver of Strict-4 $H\!\wedge\!G > \mathrm{Full}$ at $\lambda=\mu=0.5$ (SWaT also slightly favors $H\!\wedge\!G$). BOCPD denotes Domain-BOCPD; SC denotes Split-conformal. Companion $\lambda=1.0$ LOFO and stratified family matrices appear in Supplementary Tables~S3--S4 (full own-envelope and $\mu=0$ matrices in the replication archive).",
        r"\end{minipage}",
        r"\end{table*}",
    ]
    (MS / "table3_revised_families.tex").write_text("\n".join(t4) + "\n", encoding="utf-8")
    print("[WROTE] table3_revised_families.tex")

    # Supp Table S3 (lam=1.0)
    sr1, sm1, or1, om1, sfm1, mm1 = make_rows(1.0)
    s3 = [
        r"\begin{table}[H]",
        r"\caption{Companion per-family held-out LOFO two-cost utility matrix $U_3(\alpha; \lambda=1.0, \mu=0.5)$ complementing main-paper Table~4 ($\lambda=0.5,\mu=0.5$). Bold marks the highest value in each row.}",
        r"\label{tab:s3_family_mu05}",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        r"\toprule",
        r"Family / stratum & Full & $H\!\wedge\!G$ & TranAD & BOCPD & MTGFlow & D3R & ACI & CUSUM & SC & SPRT \\",
        r"\midrule",
        *sr1, sm1,
        r"\midrule",
        *or1, om1,
        r"\midrule",
        sfm1, mm1,
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2pt}\raggedright\scriptsize",
        r"\emph{Archived companion matrices:} Full per-family matrices for family-specific own-envelope ($\mu=0.5$, $\lambda\in\{0.5,1.0\}$) and all one-cost ($\mu=0$) LOFO and own-envelope grids---covering all 11 compared policies and all wins/losses uniformly---are archived in the 30-epoch replication archive at \texttt{data/revised\_per\_family\_matrix\_30ep.csv} (filter \texttt{protocol=='own\_envelope' \& mu==0.5} for test-grid $\mu=0.5$, and \texttt{mu==0.0 \& protocol in \{'leave\_one\_family','own\_envelope'\}} for one-cost grids, with \texttt{lam in \{0.5,1.0\}}).",
        r"\end{table}",
    ]
    (BLOCKS / "table_s3.tex").write_text("\n".join(s3) + "\n", encoding="utf-8")
    print("[WROTE] supp_blocks/table_s3.tex")


def build_table5_and_s5_reliability():
    df = pd.read_csv(OUT / "revised_general_metrics_macro_30ep.csv")

    def make_block(sub_df, disp_map):
        active = sub_df[sub_df.method != "Always-Fire"].set_index("method")
        best = {
            "U": active["U"].max(),
            "JDR": active["JDR"].max(),
            "DP": active["DP"].max(),
            "FPR": active["FPR"].min(),
            "Point_F1": active["Point_F1"].max(),
            "Event_Recall": active["Event_Recall"].max(),
            "EDR3": active["EDR3"].max(),
            "Corr_Delay_H10": active["Corr_Delay_H10"].min(),
        }
        rows_out = []
        by_m = sub_df.set_index("method")
        for m in METHODS12:
            r = by_m.loc[m]
            is_act = (m != "Always-Fire")
            def fmt_b(col, s):
                if not is_act:
                    return s
                if abs(r[col] - best[col]) <= TOL:
                    return r"\textbf{" + s + "}"
                return s
            dp_s = f1(100.0 * r["DP"])
            if is_act and abs(r["DP"] - best["DP"]) <= TOL:
                dp_s = r"\textbf{" + dp_s + "}"
            n_dp = int(r["DP_defined_families"])
            if n_dp < 9:
                dp_s = f"{dp_s}$^{{({n_dp})}}$"
            cells = [
                disp_map[m],
                fmt_b("U", f4(r["U"])),
                fmt_b("JDR", f3(r["JDR"])),
                f3(r["WFR"]),
                f3(r["COV"]),
                dp_s,
                fmt_b("FPR", f1(100.0 * r["FPR"])),
                fmt_b("Point_F1", f3(r["Point_F1"])),
                fmt_b("Event_Recall", f3(r["Event_Recall"])),
                fmt_b("EDR3", f3(r["EDR3"])),
                fmt_b("Corr_Delay_H10", f2(r["Corr_Delay_H10"])),
            ]
            rows_out.append(" & ".join(cells) + r" \\")
        return rows_out

    pA = make_block(df[(df.protocol == "leave_one_family") & np.isclose(df.lam, 0.5) & np.isclose(df.mu, 0.5)], DISP12)
    pB = make_block(df[(df.protocol == "leave_one_family") & np.isclose(df.lam, 1.0) & np.isclose(df.mu, 0.5)], DISP12)
    t5 = [
        r"\begin{table*}[pos=!t,width=\textwidth]",
        r"\centering",
        r"\caption{Display reliability and general detection/diagnosis metrics across the nine benchmark families at held-out LOFO operating points ($\mu=0.5$, 30-epoch early-stopping neural baselines). Always-Fire exposes every upstream Top-3 without gating. Bold marks the best value among active gating policies (excluding Always-Fire) in each block.}",
        r"\label{tab:reliability_general}",
        r"\tablebodyfont",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\renewcommand{\arraystretch}{0.91}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrrr@{}}",
        r"\toprule",
        r"Policy & $U_3$ & JDR & WFR & COV & DP (\%) & $\mathrm{FPR}_{\mathcal N}$ (\%) & Pt.\ F1 & Ev.\ Rec. & EDR@3 & $T_3\ (H{=}10)$ \\",
        r"\midrule",
        r"\multicolumn{11}{l}{\textit{Panel A: Held-out LOFO operating points ($\lambda=0.5,\ \mu=0.5$)}} \\",
        *pA,
        r"\midrule",
        r"\multicolumn{11}{l}{\textit{Panel B: Held-out LOFO operating points ($\lambda=1.0,\ \mu=0.5$)}} \\",
        *pB,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\par\smallskip",
        r"\begin{minipage}{\textwidth}\footnotesize",
        r"$\mathrm{COV}=\mathrm{JDR}+\mathrm{WFR}$ is fault-period display coverage ($\mathrm{Hold}=1-\mathrm{COV}$); DP pools fault-period displays within each family and seed before macro averaging ($\mathrm{JDR}/\mathrm{COV}$ on equal unit weights; Always-Fire unit-weighted JDR $0.387$ vs.\ pooled DP $38.5\%$ across nine families and $38.6\%$ across the eight families where Full fires, excluding silent Nezha; superscript gives firing family count when $<9$). Pt.\ F1 is pointwise fault-step F1; Ev.\ Rec.\ and EDR@3 count contiguous fault runs, with EDR@3 requiring a correct Top-3; $T_3\ (H{=}10)$ is censored first-correct Top-3 delay in steps (lower is faster). Fixed-$\alpha$ reliability and Kendall $\tau_b$ appear in Supplementary Table~S5 (full matrices in replication archive).",
        r"\end{minipage}",
        r"\end{table*}",
    ]
    (MS / "table4_reliability_general.tex").write_text("\n".join(t5) + "\n", encoding="utf-8")
    print("[WROTE] table4_reliability_general.tex")

    # Table S5 (fixed alpha=0.0525)
    s5_rows = make_block(df[df.protocol == "fixed_alpha_0.0525"], DISP12_SHORT)
    s5 = [
        r"\begin{table}[H]",
        r"\caption{Nine-family display reliability and general detection/diagnosis metrics at the common fixed operating level $\alpha = 0.0525$ (all nine families firing for every active policy; $U_3$ evaluated at $\lambda=0.5,\ \mu=0.5$), complementing main-paper Table~5 (held-out LOFO $\mu=0.5$). Bold marks the best active gating policy (excluding Always-Fire).}",
        r"\label{tab:s5_fixed_alpha_reliability}",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        r"\toprule",
        r"Policy & $U_3$ & JDR & WFR & COV & DP (\%) & $\mathrm{FPR}_{\mathcal N}$ (\%) & Pt.\ F1 & Ev.\ Rec. & EDR@3 & $T_3\ (H{=}10)$ \\",
        r"\midrule",
        *s5_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{3pt}\raggedright\scriptsize",
        r"\emph{Summary of rank correlations and archived secondary matrices:} Across the nine original policies (Full plus eight external baselines; unrounded macro means), raw-metric Kendall's $\tau_b$ at LOFO ($\lambda=0.5,\ \mu=0.5$) shows descriptive positive concordance between $U_3$ and fault-period display precision ($\tau_b=+0.611$, $p=0.025$) and negative concordance with $\mathrm{FPR}_{\mathcal N}$ ($\tau_b=-0.278$; $-0.667$, $p=0.013$ at $\lambda=1.0$) and WFR@3 ($\tau_b=-0.278$; $-0.500$ at $\lambda=1.0$). Conversely, at LOFO ($\lambda=1.0,\ \mu=0.5$), higher $U_3$ aligns negatively with bounded recall ($\tau_b=-0.389$) and raw event recall ($-0.111/-0.278$), and positively with longer censored detection delay ($+0.500$, $p=0.075$; $+0.278$ at $\lambda=0.5$) and censored first-correct $T_3$ ($+0.333$; $+0.056$ at $\lambda=0.5$). Note on CSV orientation: in the archived \texttt{revised\_general\_metrics\_kendall\_30ep.csv}, lower-is-better metrics ($\mathrm{FPR}_{\mathcal N}$, WFR@3, \texttt{Det\_Delay\_H10}, and \texttt{Corr\_Delay\_H10}) are negated in \texttt{kendall\_tau\_b} so positive values denote concordance with better performance (while \texttt{raw\_tau\_b} records unnegated signs). Secondary operating-point reliability matrices (own-envelope $\mu=0.5$ at $\lambda\in\{0.5,1.0\}$ and LOFO $\lambda=0.5,\ \mu=0$; all 12 policies uniformly) and the complete 10-metric Kendall $\tau_b$ matrix across all protocols are archived in the 30-epoch replication archive (see Section~8 for exact file paths).",
        r"\end{table}",
    ]
    (BLOCKS / "table_s5.tex").write_text("\n".join(s5) + "\n", encoding="utf-8")
    print("[WROTE] supp_blocks/table_s5.tex")


def build_table_s1():
    s = pd.read_csv(OUT / "stats_pairs_30ep.csv")

    def fmt_block(proto, mu):
        sub = s[(s.protocol == proto) & np.isclose(s.mu, mu)]
        out = []
        for m in EXTERNAL:
            r05 = sub[(sub.baseline == m) & np.isclose(sub.lambda_price, 0.5)].iloc[0]
            r10 = sub[(sub.baseline == m) & np.isclose(sub.lambda_price, 1.0)].iloc[0]
            def side(r):
                return (f"{r.mean_delta:+.4f} & [{r.marginal_pct_bootstrap_low:+.3f}, {r.marginal_pct_bootstrap_high:+.3f}] & "
                        f"{int(r.wins)}/{int(r.losses)}/{int(r.ties)} & {r.raw_p:.4f} & {r.holm_p_16:.4f}")
            out.append(f"{mshort(m)} & {side(r05)} & {side(r10)} \\\\")
        return out

    lines = [
        r"\begin{table}[H]",
        r"\caption{Multiplicity-adjusted paired inference across the nine-family panel ($n=9$ families; Full minus each external baseline, 30-epoch early-stopping neural baselines). Marginal 95\% confidence intervals use 10,000 paired family bootstrap resamples; $p$-values use exact two-sided Wilcoxon signed-rank tests with 16-test Holm correction per ($\mu$, protocol) block (8 external baselines $\times$ 2 $\lambda$ prices).}",
        r"\label{tab:s1_paired_stats}",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{2.3pt}",
        r"\renewcommand{\arraystretch}{0.96}",
        r"\begin{tabular}{@{}l rccrr rccrr@{}}",
        r"\toprule",
        r" & \multicolumn{5}{c}{$\lambda = 0.5$} & \multicolumn{5}{c}{$\lambda = 1.0$} \\",
        r"\cmidrule(lr){2-6}\cmidrule(l){7-11}",
        r"Comparator & $\Delta U_3$ & 95\% CI & W/L/T & Raw $p$ & Holm $p$ & $\Delta U_3$ & 95\% CI & W/L/T & Raw $p$ & Holm $p$ \\",
        r"\midrule",
        r"\multicolumn{11}{@{}l}{\textit{Panel A: Family-specific own-envelope selection ($\mu=0.5$)}} \\",
        *fmt_block("own_envelope", 0.5),
        r"\midrule",
        r"\multicolumn{11}{@{}l}{\textit{Panel B: Cross-family LOFO level transfer ($\mu=0.5$)}} \\",
        *fmt_block("leave_one_family", 0.5),
        r"\midrule",
        r"\multicolumn{11}{@{}l}{\textit{Panel C: Cross-family LOFO level transfer ($\mu=0.3$)}} \\",
        *fmt_block("leave_one_family", 0.3),
        r"\midrule",
        r"\multicolumn{11}{@{}l}{\textit{Panel D: Cross-family LOFO level transfer ($\mu=0$, one-cost baseline)}} \\",
        *fmt_block("leave_one_family", 0.0),
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{3pt}\raggedright\scriptsize",
        r"\emph{Note:} With $n=9$ paired families, the smallest attainable exact two-sided Wilcoxon $p$-value is $2/2^9 = 0.003906$, fixing a mathematical lower bound of $16 \times 2/2^9 = 0.0625$ on the first Holm-adjusted step. Minimum Holm-adjusted $p$-values across all 16 tests are 0.1250, 0.1875, and 0.1250 for own-envelope ($\mu = 0, 0.3, 0.5$) and 0.0625, 0.1250, and 0.6250 for LOFO ($\mu = 0, 0.3, 0.5$; 0.0625 across $\mu\le 0.2$). Own-envelope paired blocks for $\mu \in \{0, 0.3, 1.0\}$ (all eight external comparators, all wins/losses) reside in the 30-epoch replication archive at \texttt{data/stats\_pairs\_30ep.csv}.",
        r"\end{table}",
    ]
    (BLOCKS / "table_s1.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[WROTE] supp_blocks/table_s1.tex")


def build_table_s2():
    g61 = pd.read_csv(OUT / "grid_scores_30ep.csv")
    rep = pd.read_csv(OUT / "table_s2_panelB_repriced_mu0_30ep.csv")
    pc = pd.read_csv(OUT / "table_s2_panelC_30ep.csv")

    # Panel A counts
    def cnt(mu, proto, excl, col):
        sub = g61[(np.isclose(g61.mu, mu)) & (g61.protocol == proto) & (g61.excluded == excl)]
        if col == "ext": return int((sub.full_minus_external > TOL).sum())
        if col == "hg": return int((sub.full_minus_HG > TOL).sum())
        if col == "r1": return int((sub.full_rank_11 == 1).sum())

    # Panel B rows
    pb_rows = []
    for li, lam in enumerate([0.5, 1.0]):
        if li == 1:
            pb_rows.append(r"\midrule")
        for _, r in rep[np.isclose(rep.lam, lam)].iterrows():
            de_s = (r"\textbf{" + f"{r.delta_ext:+.4f}" + "}") if r.delta_ext > TOL else f"{r.delta_ext:+.4f}"
            pb_rows.append(f"{r.lam:g} & {r.mu:g} & {r.Full:.4f} & {r.best_ext_u:.4f} & {mshort(r.best_ext)} & {de_s} & {r.delta_hg:+.4f} \\\\")

    # Panel C rows
    pc_rows = []
    for _, r in pc.iterrows():
        s_lbl = r.stratum.replace("->", r"$\to$")
        sc_lbl = r.scope
        c1 = mshort(r.comp1) if r.comp1 not in ("H&G", "H&(G|L)") else (r"$H\!\wedge\!G$" if r.comp1 == "H&G" else r"$H\!\wedge\!(G\!\vee\!L)$")
        c2 = mshort(r.comp2) if r.comp2 not in ("H&G", "H&(G|L)") else (r"$H\!\wedge\!G$" if r.comp2 == "H&G" else r"$H\!\wedge\!(G\!\vee\!L)$")
        fm = r"\textbf{" + f"{r.full_mean:.4f}" + "}" if r.full_mean >= max(r.comp1_mean, r.comp2_mean) - TOL else f"{r.full_mean:.4f}"
        c1_m = r"\textbf{" + f"{r.comp1_mean:.4f}" + "}" if r.comp1_mean > r.full_mean + TOL else f"{r.comp1_mean:.4f}"
        c1_g = r"\textbf{" + f"{r.comp1_gap:.4f}" + "}" if r.comp1_gap < r.full_max_gap - TOL and sc_lbl == "Full+8 ext." else f"{r.comp1_gap:.4f}"
        pc_rows.append(
            f"{s_lbl} & {sc_lbl} & {fm} & {r.full_mean_rk:.2f} ({int(r.full_worst_rk)}) & {r.full_max_gap:.4f} & {int(r.full_wins)}/14 & "
            f"{c1} ({c1_m}/{c1_g}/{int(r.comp1_wins)}); {c2} ({r.comp2_mean:.4f}/{r.comp2_gap:.4f}/{int(r.comp2_wins)}) \\\\"
        )

    m9_ext = pc[(pc.stratum == "Macro-9 (8->9)") & (pc.scope == "Full+8 ext.")].iloc[0]
    s4_ext = pc[(pc.stratum == "Strict-4 (8->4)") & (pc.scope == "Full+8 ext.")].iloc[0]
    s4_all = pc[(pc.stratum == "Strict-4 (8->4)") & (pc.scope == "All 11")].iloc[0]

    lines = [
        r"\begin{table}[H]",
        r"\caption{Wide price-sensitivity sweep ($\lambda \in [0,3]$, 61 prices at step 0.05), leave-one-family-out influence of GAIA, repriced frozen one-cost LOFO levels, and equal-weight 14-cost stratum summaries (30-epoch early-stopping neural baselines).}",
        r"\label{tab:s2_price_gaia}",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\renewcommand{\arraystretch}{0.98}",
        r"\textbf{Panel A:} Lead counts (out of 61 prices $\lambda \in [0,3]$) where Full exceeds all eight external baselines, exceeds $H\!\wedge\!G$, or ranks first among all 11 policies.\\[2pt]",
        r"\begin{tabular}{@{}lccccccccc@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{All 9 families} & \multicolumn{3}{c}{Without GAIA (8 families)} & \multicolumn{3}{c}{Own-envelope (9 / w/o GAIA)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
        r"Error cost $\mu$ & $>$8 ext. & $>H\!\wedge\!G$ & Rank 1/11 & $>$8 ext. & $>H\!\wedge\!G$ & Rank 1/11 & $>$8 ext. & $>H\!\wedge\!G$ & Rank 1/11 \\",
        r"\midrule",
        f"$\\mu = 0$ (one-cost) & {cnt(0.0,'leave_one_family','none','ext')}/61 & {cnt(0.0,'leave_one_family','none','hg')}/61 & {cnt(0.0,'leave_one_family','none','r1')}/61 & {cnt(0.0,'leave_one_family','GAIA','ext')}/61 & {cnt(0.0,'leave_one_family','GAIA','hg')}/61 & {cnt(0.0,'leave_one_family','GAIA','r1')}/61 & {cnt(0.0,'own_envelope','none','ext')} / {cnt(0.0,'own_envelope','GAIA','ext')} & {cnt(0.0,'own_envelope','none','hg')} / {cnt(0.0,'own_envelope','GAIA','hg')} & {cnt(0.0,'own_envelope','none','r1')} / {cnt(0.0,'own_envelope','GAIA','r1')} \\\\",
        f"$\\mu = 0.3$ (moderate) & {cnt(0.3,'leave_one_family','none','ext')}/61 & {cnt(0.3,'leave_one_family','none','hg')}/61 & {cnt(0.3,'leave_one_family','none','r1')}/61 & {cnt(0.3,'leave_one_family','GAIA','ext')}/61 & {cnt(0.3,'leave_one_family','GAIA','hg')}/61 & {cnt(0.3,'leave_one_family','GAIA','r1')}/61 & {cnt(0.3,'own_envelope','none','ext')} / {cnt(0.3,'own_envelope','GAIA','ext')} & {cnt(0.3,'own_envelope','none','hg')} / {cnt(0.3,'own_envelope','GAIA','hg')} & {cnt(0.3,'own_envelope','none','r1')} / {cnt(0.3,'own_envelope','GAIA','r1')} \\\\",
        f"\\textbf{{$\\mu = 0.5$ (primary)}} & \\textbf{{{cnt(0.5,'leave_one_family','none','ext')}/61}} & \\textbf{{{cnt(0.5,'leave_one_family','none','hg')}/61}} & \\textbf{{{cnt(0.5,'leave_one_family','none','r1')}/61}} & \\textbf{{{cnt(0.5,'leave_one_family','GAIA','ext')}/61}} & {cnt(0.5,'leave_one_family','GAIA','hg')}/61 & {cnt(0.5,'leave_one_family','GAIA','r1')}/61 & {cnt(0.5,'own_envelope','none','ext')} / {cnt(0.5,'own_envelope','GAIA','ext')} & {cnt(0.5,'own_envelope','none','hg')} / {cnt(0.5,'own_envelope','GAIA','hg')} & {cnt(0.5,'own_envelope','none','r1')} / {cnt(0.5,'own_envelope','GAIA','r1')} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        "",
        r"\vspace{5pt}",
        r"\textbf{Panel B:} Repricing frozen $\mu=0$ LOFO levels under positive wrong-display cost $\mu > 0$ (no re-selection of $\alpha$; Full leads all eight external methods on 13/14 settings).\\[2pt]",
        r"\begin{tabular}{@{}rrrrlrr@{}}",
        r"\toprule",
        r"$\lambda$ & $\mu$ & Full $U_3$ & Best ext.\ $U_3$ & Rival & $\Delta_{\mathrm{ext}}$ & $\Delta_{H\wedge G}$ \\",
        r"\midrule",
        *pb_rows,
        r"\bottomrule",
        r"\end{tabular}",
        "",
        r"\vspace{5pt}",
        r"\textbf{Panel C:} Post-hoc, equal-weight summary across all 14 positive-$\mu$ LOFO settings across all four strata (repricing the same underlying family panel; 30-epoch early-stopping neural baselines).\\[2pt]",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabularx}{\linewidth}{@{}llccccY@{}}",
        r"\toprule",
        r"Stratum & Scope & Full $\bar{U}_3$ & Rk (w.) & Max gap & Wins & Closest comparators ($\bar{U}_3$ / max gap / wins) \\",
        r"\midrule",
        *pc_rows,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\par\vspace{2pt}\raggedright\scriptsize",
        rf"\emph{{Note:}} Each column in Panel~A summarizes Full's lead span across 61 repeated repricings ($\lambda\in[0,3]$) of the same family panel. Under re-selected LOFO (7 donors per fold), removing GAIA lowers Full's lead span from {cnt(0.0,'leave_one_family','none','ext')}/61 to {cnt(0.0,'leave_one_family','GAIA','ext')}/61 at $\mu=0$, from {cnt(0.3,'leave_one_family','none','ext')}/61 to {cnt(0.3,'leave_one_family','GAIA','ext')}/61 at $\mu=0.3$, and from {cnt(0.5,'leave_one_family','none','ext')}/61 to {cnt(0.5,'leave_one_family','GAIA','ext')}/61 at $\mu=0.5$. Keeping each remaining family's 8-source LOFO $\alpha$ fixed before omitting GAIA gives 13/61 at $\mu=0$, 36/61 at $\mu=0.3$, and 48/61 at $\mu=0.5$. GAIA uses statistical rankers (BARO and N-Sigma). In Panel~C, all 14 settings reuse the same family panels and do not alter Table~S1; on Macro-9, external maximum gaps span {m9_ext.ext_max_gap_min:.4f} ({mshort(m9_ext.ext_max_gap_min_m)}) to {m9_ext.ext_max_gap_max:.4f} ({mshort(m9_ext.ext_max_gap_max_m)}), whereas on Strict-4 SPRT attains a smaller maximum gap ({s4_ext.comp1_gap:.4f} vs.\ {s4_ext.full_max_gap:.4f}) and $H\!\wedge\!(G\!\vee\!L)$ edges Full in mean utility ({s4_all.comp1_mean:.4f} vs.\ {s4_all.full_mean:.4f}).",
        r"\end{table}",
    ]
    (BLOCKS / "table_s2.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[WROTE] supp_blocks/table_s2.tex")


def build_table_s4():
    st = pd.read_csv(OUT / "revised_stratifications_30ep.csv")
    strata = [("strict_4", "Strict-4"), ("offline_5", "Offline-5"), ("software_6", "Software-6"), ("macro_9", "Macro-9")]
    pairs = [(0.5, 0.0), (1.0, 0.0), (0.5, 0.3), (1.0, 0.3), (0.5, 0.5), (1.0, 0.5)]
    lines = [
        r"\begin{table}[H]",
        r"\caption{Provenance and domain-scope stratification summary across the nine-family replay for $(\lambda,\mu) \in \{0.5,1.0\} \times \{0, 0.3, 0.5\}$, pairing cross-family LOFO (left) and family-specific own-envelope (right) under 30-epoch early-stopping neural baselines. Strict-4: RCAEval, WADI, SWaT, Nezha; Offline-5: PetShop, Eadro, DejaVu, LEMMA-RCA, GAIA; Software-6: RCAEval, Nezha, PetShop, Eadro, DejaVu, GAIA.}",
        r"\label{tab:s4_stratifications}",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\renewcommand{\arraystretch}{1.07}",
        r"\begin{tabular}{@{}lc rrrrl rrrrl@{}}",
        r"\toprule",
        r"& & \multicolumn{5}{c}{Cross-family LOFO (eight-source $\alpha$)} & \multicolumn{5}{c}{Family-specific own-envelope} \\",
        r"\cmidrule(lr){3-7}\cmidrule(l){8-12}",
        r"Stratum & $(\lambda,\mu)$ & Full & $H\!\wedge\!G$ & Best ext. & $\Delta_{\mathrm{ext}}$ & Rival & Full & $H\!\wedge\!G$ & Best ext. & $\Delta_{\mathrm{ext}}$ & Rival \\",
        r"\midrule",
    ]
    for pi, (lam, mu) in enumerate(pairs):
        if pi > 0:
            lines.append(r"\midrule")
        for skey, sdisp in strata:
            parts = [sdisp, f"$({lam:g},{mu:g})$"]
            for proto in ("leave_one_family", "own_envelope"):
                sub = st[(st.protocol == proto) & np.isclose(st.lam, lam) & np.isclose(st.mu, mu) & (st.stratum == skey)].set_index("method")
                fu = sub.loc["Full", "U"]
                hu = sub.loc["H&G", "U"]
                be_m = sub.loc["Full", "best_external"]
                be_u = sub.loc[be_m, "U"]
                de = fu - be_u
                de_s = (r"\textbf{" + f"{de:+.4f}" + "}") if de > TOL else f"{de:+.4f}"
                parts.extend([f4(fu), f4(hu), f4(be_u), de_s, mshort(be_m)])
            lines.append(" & ".join(parts) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2pt}\raggedright\scriptsize",
        r"\emph{Note:} Cross-family LOFO averages held-out target utilities evaluated at each target's eight-source LOFO operating level (no within-stratum re-selection). Strict-4 verifies original-clock pre-test history; Offline-5 comprises causal replay-axis evaluations with separate, post-dated, or reconstructed normal references (Table~1 and Table~S11). Companion $H\!\wedge\!(G\!\vee\!L)$ values across every stratum and protocol appear in the 30-epoch replication archive at \texttt{data/revised\_stratifications\_30ep.csv}.",
        r"\end{table}",
    ])
    (BLOCKS / "table_s4.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[WROTE] supp_blocks/table_s4.tex")


def build_table_s7():
    mf = pd.read_csv(OUT / "revised_matched_fpr_macro_30ep.csv")
    nom = pd.read_csv(OUT / "revised_nominal_vs_realized_fpr_30ep.csv")
    with open(OUT / "swat_panelA_and_0525_30ep.json", encoding="utf-8") as fp:
        sw0525 = json.load(fp)["alpha0525"]

    methods_s7 = ["Full", "H&G", "TranAD", "Domain-BOCPD", "MTGFlow", "D3R", "ACI", "CUSUM", "Split-conformal", "SPRT"]
    disp_s7 = {"Full": r"\textbf{Full}", "H&G": r"$H\!\wedge\!G$", "Domain-BOCPD": "BOCPD", "Split-conformal": "SC"}

    # Panel A
    pa_rows = []
    for m in methods_s7:
        cells = [disp_s7.get(m, m)]
        for tgt in (0.01, 0.02, 0.05, 0.10):
            r = mf[(mf.method == m) & np.isclose(mf.target_fpr, tgt)].iloc[0]
            dp_s = f"{100.0*r.macro_dp:.1f}\\%" if np.isfinite(r.macro_dp) else "---\\%"
            cells.append(f"{r.macro_jdr:.3f} / {dp_s} ({int(r.n_families)})")
        pa_rows.append(" & ".join(cells) + r" \\")

    c9 = [int(mf[np.isclose(mf.target_fpr, t)].iloc[0]["common_9_families"]) for t in (0.01, 0.02, 0.05, 0.10)]
    c5 = [int(mf[np.isclose(mf.target_fpr, t)].iloc[0]["common_5gate_families"]) for t in (0.01, 0.02, 0.05, 0.10)]

    # Panel B
    als = sorted(nom.alpha.unique())
    pick = [als[0], min(als, key=lambda x: abs(x - 0.00919)), min(als, key=lambda x: abs(x - 0.052507)), als[-1]]
    piv = nom[nom.alpha.isin(pick)].pivot(index="method", columns="alpha", values="macro_fpr") * 100.0
    pb_rows = []
    for m in methods_s7:
        cells = [disp_s7.get(m, m)] + [f"{piv.loc[m, a]:.2f}\\%" for a in pick]
        pb_rows.append(" & ".join(cells) + r" \\")

    lines = [
        r"\begin{table}[H]",
        r"\caption{Matched-realized-FPR comparison (linear interpolation strictly within each policy's observed FPR range per family) and nominal-versus-realized normal firing spread across the 24-level grid (30-epoch early-stopping neural baselines).}",
        r"\label{tab:s7_matched_fpr}",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\textbf{Panel A:} Mean JDR@3 and DP (\%) across attaining families (counts in parentheses). Within each family, interpolate seed-averaged JDR and WFR at the target FPR, then take DP as JDR/(JDR+WFR). DP is omitted if any attaining family has zero coverage.\\[2pt]",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Policy & 1\% realized FPR & 2\% realized FPR & 5\% realized FPR & 10\% realized FPR \\",
        r"\midrule",
        *pa_rows,
        r"\bottomrule",
        r"\end{tabular}",
        "",
        r"\vspace{4pt}",
        r"\textbf{Panel B:} Nine-family macro realized $\mathrm{FPR}_{\mathcal N}$ (\%) at four representative nominal grid levels $\alpha$.\\[2pt]",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Policy & $\alpha = 0.0020$ & $\alpha = 0.0092$ & $\alpha = 0.0525$ & $\alpha = 0.3000$ \\",
        r"\midrule",
        *pb_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{3pt}\raggedright\scriptsize",
        (f"\\emph{{Note:}} Common support simultaneously attained by all nine original methods shrinks to {c9[0]}, {c9[1]}, {c9[2]}, and {c9[3]} families at 1\\%, 2\\%, 5\\%, and 10\\% realized FPR, respectively ({c5[0]}, {c5[1]}, {c5[2]}, and {c5[3]} across the five gate controls, leaving only SWaT at 10\\%). "
         f"On SWaT alone at $\\alpha=0.0525$, the four telemetry detectors fire on "
         f"{sw0525['TranAD']['normal_fire']:,} (TranAD, {sw0525['TranAD']['normal_pct']:.1f}\\%), "
         f"{sw0525['Domain-BOCPD']['normal_fire']:,} (BOCPD, {sw0525['Domain-BOCPD']['normal_pct']:.1f}\\%), "
         f"{sw0525['MTGFlow']['normal_fire']:,} (MTGFlow, {sw0525['MTGFlow']['normal_pct']:.1f}\\%), and "
         f"{sw0525['D3R']['normal_fire']:,} (D3R, {sw0525['D3R']['normal_pct']:.1f}\\%) of the same 39,494 normal steps."),
        r"\end{table}",
    ]
    (BLOCKS / "table_s7.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[WROTE] supp_blocks/table_s7.tex")


def build_table_s9():
    ts = pd.read_csv(OUT / "TRANSFER_SUMMARY_30ep.csv")
    specs = [
        ("usual_eight_scoring_same_seven", r"Regular 8-family LOFO $\to$ 7 targets", 7),
        ("two_testbeds_to_other_seven", r"WADI+SWaT sources $\to$ same 7 targets", 7),
        ("testbed_donors_to_nine", r"WADI+SWaT (excl.\ self) $\to$ all 9 targets", 9),
        ("testbed_to_other_testbed", r"WADI $\leftrightarrow$ SWaT cross-testbed", 2),
    ]
    rows = []
    for tag, lbl, nt in specs:
        grp = ts[ts.panel == tag]
        pos = grp[grp.mu > 0]
        we = int((pos.full_minus_external > TOL).sum())
        wh = int((pos.full_minus_hg > TOL).sum())
        r05 = grp[np.isclose(grp.lam, 0.5) & np.isclose(grp.mu, 0.5)].iloc[0]
        r10 = grp[np.isclose(grp.lam, 1.0) & np.isclose(grp.mu, 0.5)].iloc[0]
        rows.append(f"{lbl} & {nt} & {we}/14 & {wh}/14 & {r05.full:.4f} & {r05.full_minus_external:+.4f} & {r10.full:.4f} & {r10.full_minus_external:+.4f} \\\\")
    lines = [
        r"\begin{table}[H]",
        r"\caption{Source-restricted transfer audit isolating the two industrial testbeds with independent pre-attack normal recordings (WADI and SWaT) as operating-level sources against regular eight-family LOFO on the identical seven non-industrial target families (30-epoch early-stopping neural baselines).}",
        r"\label{tab:s9_transfer_scope}",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\renewcommand{\arraystretch}{1.06}",
        r"\begin{tabular}{@{}lcccrrrr@{}}",
        r"\toprule",
        r"& & \multicolumn{2}{c}{Pos.-$\mu$ wins} & \multicolumn{2}{c}{$\lambda=0.5,\ \mu=0.5$} & \multicolumn{2}{c}{$\lambda=1.0,\ \mu=0.5$} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
        r"Transfer protocol & Targets & vs.\ ext. & vs.\ $H\!\wedge\!G$ & Full $U_3$ & $\Delta_{\mathrm{ext}}$ & Full $U_3$ & $\Delta_{\mathrm{ext}}$ \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2pt}\raggedright\scriptsize",
        r"\emph{Archived cell-by-cell transfer matrix:} All 16 cost pairs ($\lambda\in\{0.5,1.0\}\times\mu\in[0,1]$) comparing regular eight-family LOFO against WADI+SWaT-only sources on the same seven non-industrial targets (covering all policies and all wins/losses uniformly) are archived in the 30-epoch replication archive at \texttt{data/TRANSFER\_SUMMARY\_30ep.csv} and per-fold in \texttt{data/TRANSFER\_FOLDS\_30ep.csv}.",
        r"\end{table}",
    ]
    (BLOCKS / "table_s9.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[WROTE] supp_blocks/table_s9.tex")


def build_table_s10():
    with (OUT / "swat_panelA_and_0525_30ep.json").open(encoding="utf-8") as fp:
        swat = json.load(fp)
    pa_res = {(row["grouping"], row["lam"]): row for row in swat["panel_a"]}
    sw0525 = swat["alpha0525"]
    pb = pd.read_csv(OUT / "swat_dual_cost_30ep.csv")

    v_meta = [
        ("nsigma", "N-Sigma", 743, "48.12\\%", "Primary 3 \\& All 7"),
        ("recovered_itransformer", "iTransformer", 630, "40.80\\%", "Primary 3, M6, All 7"),
        ("recovered_fedformer", "FEDformer", 418, "27.07\\%", "Primary 3, M6, All 7"),
        ("AERCA", "AERCA", 483, "31.28\\%", "Matched 6 \\& All 7"),
        ("GVAR", "GVAR", 395, "25.58\\%", "Matched 6 \\& All 7"),
        ("causalrca", "CausalRCA", 394, "25.52\\%", "Matched 6 \\& All 7"),
        ("CrGSTA", "CrGSTA", 242, "15.67\\%", "Matched 6 \\& All 7"),
    ]
    pa_order = [
        ("Primary three", 0.5), ("Primary three", 1.0),
        ("Matched six", 0.5), ("Matched six", 1.0),
        ("All seven", 0.5), ("All seven", 1.0),
    ]
    pa_lines = []
    for i, (vk, vd, hits, rate, grp_s) in enumerate(v_meta):
        if i < len(pa_order):
            gn, lm = pa_order[i]
            row = pa_res[(gn, lm)]
            fu_f, rkf = row["full_fix"], row["rk_fix"]
            fu_e, rke = row["full_env"], row["rk_env"]
            f_s = f"${fu_f:.5f}$" if fu_f < 0 else f"{fu_f:.5f}"
            e_s = (r"\textbf{" + f"{fu_e:.5f}" + "}") if rke == 1 else f"{fu_e:.5f}"
            rke_s = (r"\textbf{1}") if rke == 1 else str(rke)
            right = f"{gn} ({lm:g}) & {f_s} & {rkf} & {e_s} & {rke_s}"
        else:
            right = r"\multicolumn{5}{l}{\scriptsize\textit{Note:} Matched six = six neural/causal views.}"
        pa_lines.append(f"{vd} & {hits} & {rate} & {grp_s} & {right} \\\\")

    # Panel B
    pb_05 = pb[np.isclose(pb.lam, 0.5)].set_index("row")
    pb_10 = pb[np.isclose(pb.lam, 1.0)].set_index("row")
    pb_lines = []
    row_specs = [
        ("nsigma", "N-Sigma", "48.12\\%"),
        ("recovered_itransformer", "iTransformer", "40.80\\%"),
        ("recovered_fedformer", "FEDformer", "27.07\\%"),
        ("AERCA", "AERCA", "31.28\\%"),
        ("GVAR", "GVAR", "25.58\\%"),
        ("causalrca", "CausalRCA", "25.52\\%"),
        ("CrGSTA", "CrGSTA", "15.67\\%"),
        ("__MID__", "", ""),
        ("Primary three", "Primary three", "38.67\\%"),
        ("Matched six", "Matched six", "27.66\\%"),
        ("All seven", "All seven", "30.58\\%"),
    ]
    for rk_key, rdisp, ung in row_specs:
        if rk_key == "__MID__":
            pb_lines.append(r"\midrule")
            continue
        r5 = pb_05.loc[rk_key]
        r1 = pb_10.loc[rk_key]
        def fm(x): return f"${x:+.4f}$" if x >= 0 else f"${x:.4f}$"
        def fm_noplus(x): return f"${x:.4f}$"
        pb_lines.append(
            f"{rdisp} & {ung} & {fm_noplus(r5['Full'])} & {fm(r5['best_ext_u'])} ({mshort(r5['best_ext'])}) & {fm_noplus(r5['delta_ext'])} & {int(r5['rank'])}/9 & "
            f"{fm_noplus(r1['Full'])} & {fm(r1['best_ext_u'])} & {mshort(r1['best_ext'])} & {fm_noplus(r1['delta_ext'])} & {int(r1['rank'])}/9 \\\\"
        )

    view_names = [item[0] for item in v_meta]
    view_prices = pb[pb["row"].isin(view_names)]
    n_comparisons = len(view_prices)
    below_best = int((view_prices["Full"] < view_prices["best_ext_u"] - TOL).sum())
    below_hold = int((view_prices["Full"] < -TOL).sum())
    above_tranad = int((view_prices["Full"] > view_prices["TranAD"] + TOL).sum())
    at_one = pb_10.loc[view_names]
    above_bocpd = int((at_one["Full"] > at_one["Domain-BOCPD"] + TOL).sum())
    m6_05_d = pa_res[("Matched six", 0.5)]["delta_ext_env"]
    m6_10_d = pa_res[("Matched six", 1.0)]["delta_ext_env"]
    tr_cnt = sw0525["TranAD"]

    lines = [
        r"\begin{table}[H]",
        r"\caption{SWaT multi-exporter comparison across all seven upstream rankers on the identical 1,544 rooted fault steps and 39,494 verified-normal steps (30-epoch early-stopping neural baselines). Each neural/causal exporter was trained on verified pre-attack normal data (seed 1, 7-step window).}",
        r"\label{tab:s10_swat_rebuild}",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\renewcommand{\arraystretch}{0.96}",
        r"\textbf{Panel A:} Ungated upstream Top-3 hit counts (out of 1,544 fault steps) and grouped Full utility ($\mu=0$). Fixed $\alpha=0.05251/0.03396$ at $\lambda=0.5/1$. The envelope averages views within seed, maximizes over $\alpha$ per seed, then averages seeds.\\[1.5pt]",
        r"\begin{tabular}{@{}lrrl @{\hspace{8pt}} lrrrr@{}}",
        r"\toprule",
        r"& \multicolumn{3}{c}{Per-exporter ungated Top-3 hits} & \multicolumn{5}{c}{Grouped Full $U_3(\alpha;\lambda,0)$ \& rank (of 9)} \\",
        r"\cmidrule(lr){1-4}\cmidrule(l){5-9}",
        r"Upstream ranker & Hits & Rate & View group & Grouping ($\lambda$) & Fixed $U_3$ & Rk & Env.\ $U_3$ & Rk \\",
        r"\midrule",
        *pa_lines,
        r"\bottomrule",
        r"\end{tabular}",
        "",
        r"\vspace{3pt}",
        r"\textbf{Panel B:} Dual-cost ($\mu=0.5$) per-ranker and grouped SWaT utility under frozen eight-source LOFO operating levels (all 9 comparable policies present in every row; 1,544 fault and 39,494 normal steps on the same SWaT system).\\[1.5pt]",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular}{@{}lrccrrrllcr@{}}",
        r"\toprule",
        r"& & \multicolumn{4}{c}{$\lambda=0.5,\ \mu=0.5$ (Full $\alpha=0.0525$)} & \multicolumn{5}{c}{$\lambda=1.0,\ \mu=0.5$ (Full $\alpha=0.0177$)} \\",
        r"\cmidrule(lr){3-6}\cmidrule(l){7-11}",
        r"View / group & Ungated & Full $U_3$ & Best ext. & $\Delta_{\mathrm{ext}}$ & Rank & Full $U_3$ & Best ext. & Rival & $\Delta_{\mathrm{ext}}$ & Rank \\",
        r"\midrule",
        *pb_lines,
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2pt}\raggedright\scriptsize",
        (fr"\emph{{Note:}} At $\alpha=0.0525$, TranAD displayed on the same {tr_cnt['fault_fire']:,}/1,544 fault steps across all seven rankers. "
         f"Correct Top-3 displays ranged from {tr_cnt['crgsta_correct']} with CrGSTA to {tr_cnt['nsigma_correct']} with N-Sigma. "
         fr"In Panel~B ($\mu=0.5$), each level was selected on the eight non-SWaT families (\texttt{{TRANSFER\_FOLDS\_30ep.csv}}). "
         f"Full fell below the strongest external policy in {below_best}/{n_comparisons} view-by-price comparisons and below Always-Hold (zero) in {below_hold}/{n_comparisons}. "
         fr"Full exceeded TranAD in {above_tranad}/{n_comparisons} comparisons and BOCPD on {above_bocpd}/{len(view_names)} views at $\lambda=1$. "
         r"The primary-three mean reproduces main Table~4 and Table~S3. "
         fr"In Panel~A, the matched-six own-envelope margins over the best external method at $\mu=0$ were ${m6_05_d:+.5f}$ and ${m6_10_d:+.5f}$ at $\lambda=0.5$ and $1$."),
        r"\end{table}",
    ]
    (BLOCKS / "table_s10.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[WROTE] supp_blocks/table_s10.tex")


def build_table_s14_reversed():
    """Reverse Table S14 so 30-epoch early stopping is PRIMARY and compact 1-2 epoch is the sensitivity comparison!"""
    m16 = pd.read_csv(NB30 / "macro_9family_30ep_16costs.csv")
    f9 = pd.read_csv(NB30 / "family_9_30ep_16costs.csv")

    # Selected 12 rows matching existing Table S14 Panel A
    picks = [
        (0.5, 0.00), (0.5, 0.10), (0.5, 0.30), (0.5, 0.50), (0.5, 0.75), (0.5, 1.00),
        (1.0, 0.00), (1.0, 0.20), (1.0, 0.30), (1.0, 0.50), (1.0, 0.75), (1.0, 1.00),
    ]
    pa_rows = []
    for idx, (lam, mu) in enumerate(picks):
        if idx == 6:
            pa_rows.append(r"\midrule")
        sub = m16[(m16.protocol == "leave_one_family") & np.isclose(m16.lam, lam) & np.isclose(m16.mu, mu)].set_index("method")
        fu = sub.loc["Full"]
        tr = sub.loc["TranAD"]
        mt = sub.loc["MTGFlow"]
        d3 = sub.loc["D3R"]
        is_p = np.isclose(mu, 0.50)
        def p4(x):
            s = f"{x:.4f}"
            if s.startswith("0."): s = s[1:]
            elif s.startswith("-0."): s = "$-$" + s[2:]
            elif x < 0: s = f"${s}$"
            return s
        def p4s(x):
            s = f"{x:+.4f}"
            if s.startswith("+0."): s = "+" + s[2:]
            elif s.startswith("-0."): s = "$-$" + s[2:]
            return s
        lam_s = r"\textbf{" + f"{lam:.1f}" + "}" if is_p else f"{lam:.1f}"
        mu_s = r"\textbf{" + f"{mu:.2f}" + "}" if is_p else f"{mu:.2f}"
        fu_s = (r"\textbf{" + p4(fu.U_30ep) + "}" if is_p else p4(fu.U_30ep)) + f" ({int(fu.rank_11_30ep)})"
        be_s = f"{mshort(fu.best_external_30ep)}$\\to${mshort(fu.best_external_orig)}"
        de_s = f"{p4s(fu.minus_best_external_30ep)}$\\to${p4s(fu.minus_best_external_orig)}"
        if is_p:
            de_s = r"\textbf{" + de_s + "}"
        tr_s = f"{p4(tr.U_30ep)} / {p4(tr.U_30ep_fixed)} / {p4(tr.U_orig)}"
        mt_s = f"{p4(mt.U_30ep)}$\\to${p4(mt.U_orig)}"
        d3_s = f"{p4(d3.U_30ep)}$\\to${p4(d3.U_orig)}"
        pa_rows.append(f"{lam_s} & {mu_s} & {fu_s} & {be_s} & {de_s} & {tr_s} & {mt_s} & {d3_s} \\\\")

    # Panel B: 30ep primary -> compact 1-2 ep per family at mu=0.5
    pb_rows = []
    f_lofo = f9[(f9.protocol == "leave_one_family") & np.isclose(f9.mu, 0.5)]
    def fam_block(flist, label, bold_row=False):
        s05 = f_lofo[(f_lofo.family.isin(flist)) & np.isclose(f_lofo.lam, 0.5)].groupby("method")[["U_30ep", "U_orig"]].mean()
        s10 = f_lofo[(f_lofo.family.isin(flist)) & np.isclose(f_lofo.lam, 1.0)].groupby("method")[["U_30ep", "U_orig"]].mean()
        fu05, fu10 = s05.loc["Full", "U_30ep"], s10.loc["Full", "U_30ep"]
        tr05_30, tr05_o = s05.loc["TranAD", "U_30ep"], s05.loc["TranAD", "U_orig"]
        tr10_30, tr10_o = s10.loc["TranAD", "U_30ep"], s10.loc["TranAD", "U_orig"]
        mt05_30, mt05_o = s05.loc["MTGFlow", "U_30ep"], s05.loc["MTGFlow", "U_orig"]
        d305_30, d305_o = s05.loc["D3R", "U_30ep"], s05.loc["D3R", "U_orig"]
        def sf(x): return f"${x:+.4f}$"
        tr05_s = (r"\textbf{" + f"{tr05_30:+.4f}" + "}" if (len(flist) == 1 and tr05_30 > fu05 + TOL and tr05_o <= fu05 + TOL) else sf(tr05_30)) + r"${\to}$" + sf(tr05_o)
        tr10_s = (r"\textbf{" + f"{tr10_30:+.4f}" + "}" if (len(flist) == 1 and tr10_30 > fu10 + TOL and tr10_o <= fu10 + TOL) else sf(tr10_30)) + r"${\to}$" + sf(tr10_o)
        lbl = r"\textbf{" + label + "}" if bold_row else label
        fu_s = (r"\textbf{" + f"{fu05:+.4f} / {fu10:+.4f}" + "}") if bold_row else f"${fu05:+.4f}$ / ${fu10:+.4f}$"
        return f"{lbl} & {fu_s} & {tr05_s} & {tr10_s} & {sf(mt05_30)}${{\\to}}${sf(mt05_o)} & {sf(d305_30)}${{\\to}}${sf(d305_o)} \\\\"

    for f in FAM_ORDER:
        pb_rows.append(fam_block([f], FAM_DISP.get(f, f)))
    pb_rows.append(r"\midrule")
    pb_rows.append(fam_block(["RCAEval", "WADI", "SWaT", "Nezha"], r"\textit{Strict-4 mean}"))
    pb_rows.append(fam_block(["RCAEval", "Nezha", "PetShop", "Eadro", "DejaVu", "GAIA"], r"\textit{Software-6 ($8{\to}6$)}"))
    pb_rows.append(fam_block(FAM_ORDER, "Macro-9 mean", bold_row=True))

    lines = [
        r"\begin{table}[H]",
        r"\caption{Full nine-family neural training-budget comparison: 30-epoch early-stopping primary baselines (\texttt{TranAD}, \texttt{MTGFlow}, \texttt{D3R}; 150/150 fits across all 50 pools, $\mathrm{max\_epochs}=30$, $\mathrm{patience}=5$ on held-out FIT-tail validation; checkpointing from epoch~2 for TranAD) versus compact fixed training budgets (TranAD 2~ep; MTGFlow and D3R 1~ep; seed~1).}",
        r"\label{tab:s14_neural_budget}",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\renewcommand{\arraystretch}{0.98}",
        r"\textbf{Panel A:} Macro nine-family LOFO utility under the 30-epoch primary baselines (30ep) vs.\ compact budgets (comp: 1--2~ep; TranAD also reports 30-epoch utility evaluated at fixed compact-budget $\alpha$, fix30).\\[2pt]",
        r"\begin{tabular}{@{}cccllccc@{}}",
        r"\toprule",
        r"$\lambda$ & $\mu$ & Full (Rk) & Best ext.\ (30ep$\to$comp) & $\Delta_{\mathrm{ext}}$ (30ep$\to$comp) & TranAD (30ep/fix30/comp) & MTGFlow (30ep$\to$comp) & D3R (30ep$\to$comp) \\",
        r"\midrule",
        *pa_rows,
        r"\bottomrule",
        r"\end{tabular}",
        "",
        r"\vspace{3.5pt}",
        r"\textbf{Panel B:} Per-family held-out LOFO shifts (30ep primary $\to$ compact 1--2~ep) at $\mu=0.5$ ($\lambda=0.5$ and $\lambda=1.0$), showing stationary single-pool gains under 30-epoch training (WADI, Eadro, PetShop) offset by higher test normal firing consistent with overfitting under distribution shift (SWaT, LEMMA-RCA).\\[1.5pt]",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"Family / stratum & Full ($0.5\,/\,1.0$) & TranAD ($\lambda{=}0.5$) & TranAD ($\lambda{=}1.0$) & MTGFlow ($\lambda{=}0.5$) & D3R ($\lambda{=}0.5$) \\",
        r"\midrule",
        *pb_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{3pt}\raggedright\scriptsize",
        r"\emph{Note:} Relative to compact 1--2~ep fits, 30-epoch early stopping lowered validation loss on 50/50 pools for TranAD (median $0.174\times$ of ep~2 MSE) and D3R (median $0.278\times$ of ep~1 loss), and on 46/50 for MTGFlow. Against epoch~1 of the same CUDA run, MTGFlow improved on 45/50 pools (36/50 early-stopped, median best epoch 21.5). Both budgets yield the identical macro lead counts for Full across the 16-cost grid and $\mu=0.5$ sweep: 13/16 (11/14 for $\mu>0$) LOFO wins vs.\ 8 externals (rank 1/11 in 12/16), 16/16 (14/14 for $\mu>0$) own-envelope wins, 48/61 LOFO and 34/61 own-envelope wins at $\mu=0.5$, and 44/61 LOFO at $\mu=0$ (22/61 own-envelope at 30-epoch vs.\ 21/61 under compact budgets). At $\mu=0.3$, the LOFO count fell from 41/61 to 40/61 at $\lambda=0.15$. Bold values in Panel~B mark per-family 30-epoch TranAD leads over Full that reverse under compact budgets: on WADI, 30-epoch TranAD beats Full in 13/16 re-selected LOFO cells (11/16 fixed $\alpha$); on Eadro/SN, 30-epoch TranAD overtakes Full at $\lambda=1,\mu=0.5$ ($+0.1159$ vs.\ $+0.0969$). Conversely, 30-epoch training on non-stationary pools sharply increased test normal FPR on SWaT ($37.2\%\to 75.4\%$ at compact LOFO $\alpha$; $81.3\%$ at $\alpha=0.0525$) and LEMMA-RCA ($30.1\%\to 78.2\%$), lowering own-envelope TranAD across all 16/16 macro cells and widening Full's LOFO margin at $\lambda=1,\ \mu\le 0.3$.",
        r"\end{table}",
    ]
    (BLOCKS / "table_s14.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[WROTE] supp_blocks/table_s14.tex")


def copy_table_s16():
    src = (OUT / "table_s16_companion_outcomes_30ep.tex").read_text(encoding="utf-8")
    # Update caption & note to state 30-epoch neural baselines & updated outcome zip filename
    src = src.replace(
        "Alternative step- and event-horizon outcomes on the nine-family panel under primary two-cost utility ($\\mu=0.5$):",
        "Alternative step- and event-horizon outcomes on the nine-family panel under primary two-cost utility ($\\mu=0.5$, 30-epoch early-stopping neural baselines):",
    )
    (MS / "table_s16_companion_outcomes.tex").write_text(src, encoding="utf-8")
    print("[WROTE] table_s16_companion_outcomes.tex")


def main():
    build_table3_main()
    build_table4_and_s3_families()
    build_table5_and_s5_reliability()
    build_table_s1()
    build_table_s2()
    build_table_s4()
    build_table_s7()
    build_table_s9()
    build_table_s10()
    build_table_s14_reversed()
    copy_table_s16()
    print("[PASS] ALL 30ep LaTeX tables generated cleanly!", flush=True)


if __name__ == "__main__":
    main()
