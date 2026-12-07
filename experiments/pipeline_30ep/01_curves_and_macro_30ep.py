"""Rebuild all 9-family macro, per-family, paired-inference, 61-price, matched-FPR,
transfer-scope, software-transfer, and SWaT 7-view tables under 30-epoch early-stopping
neural baselines (TranAD, MTGFlow, D3R).

Self-verifies:
  1) use_30ep=False reproduces sweep.read_curves() to <= 2e-12.
  2) use_30ep=True reproduces macro_9family_30ep_16costs.csv to <= 2e-12.
"""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

OUT = Path(__file__).resolve().parent
FINAL = OUT.parent
REV = FINAL.parents[1]
EXP = REV / "04_clean_protocol_experiments"
NB30 = FINAL / "additional_review_work/neural_budget_full_30ep"

for p in [
    NB30,
    FINAL,
    REV / "02_revision_experiments/nine_family_lambda_20261203",
    REV / "02_revision_experiments/revision_assessment_20261203",
    REV / "INDEPENDENT_REVIEW_PACKAGE/06_SOURCE_CODE/experiments",
    EXP / "D8_offline_replay_20261203/three_gates",
    EXP / "D8_offline_replay_20261203/ad_rca",
]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import evaluate_all_9families as e30
import sweep
import review_sensitivity as rs
from safe_threshold_diagnostic import holm_adjust, paired_bootstrap_ci
from part1_ablation_and_curves import compute_matched_fpr

FAMILIES = list(sweep.FAMILIES)
METHODS11 = list(sweep.METHODS)
EXTERNAL = list(sweep.compare.EXTERNAL)
METHODS9 = ["Full", *EXTERNAL]
ALPHA = np.asarray(sweep.ALPHA, dtype=float)
MUS16 = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
PRICES2 = [0.5, 1.0]
PRICES61 = np.arange(61) / 20.0
TOL = 1e-12

STRICT4 = ["RCAEval", "WADI", "SWaT", "Nezha"]
OFFLINE5 = ["PetShop", "Eadro", "DejaVu", "LEMMA", "GAIA"]
SOFT6 = ["RCAEval", "Nezha", "PetShop", "Eadro", "DejaVu", "GAIA"]
IND2 = ("WADI", "SWaT")


def exact_wilcoxon_test(delta: np.ndarray):
    nonzero = delta[np.abs(delta) > TOL]
    k = len(nonzero)
    if k == 0:
        return 1.0, 0.0, 0
    ranked = rankdata(np.abs(nonzero))
    observed = float((ranked * np.sign(nonzero)).sum())
    centered = np.asarray(list(product([-1.0, 1.0], repeat=k))) @ ranked
    enumerated = float(np.mean(np.abs(centered) >= abs(observed) - 1e-12))
    stat = wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided", method="auto")
    np.testing.assert_allclose(stat.pvalue, enumerated, atol=1e-14, rtol=0)
    return enumerated, float(stat.statistic), k


def lofo_and_own_select(curves, families, prices, mu, methods=METHODS11):
    """Return DataFrame of per-family utilities for both own_envelope and leave_one_family,
    plus selected alpha indices for LOFO."""
    rows = []
    lofo_idx = {}
    for m in methods:
        mean_rates = {f: curves[(f, m)].mean(axis=0) for f in families}
        for f in families:
            trial = curves[(f, m)]  # (n_seed, 24, 3)
            for lam in prices:
                u_s = trial[:, :, 0] - lam * trial[:, :, 1] - mu * trial[:, :, 2]
                own_u = float(u_s.max(axis=1).mean())
                train = np.mean([mean_rates[g] for g in families if g != f], axis=0)
                tu = train[:, 0] - lam * train[:, 1] - mu * train[:, 2]
                tied = np.flatnonzero(tu >= tu.max() - TOL)
                chosen = int(min(tied, key=lambda j: (train[j, 1], ALPHA[j])))
                r_f = mean_rates[f][chosen]
                lofo_u = float(r_f[0] - lam * r_f[1] - mu * r_f[2])
                lofo_idx[(f, m, lam)] = chosen
                rows.append((f, m, lam, mu, "own_envelope", own_u, -1))
                rows.append((f, m, lam, mu, "leave_one_family", lofo_u, chosen))
    return pd.DataFrame(rows, columns=["family", "method", "lam", "mu", "protocol", "U", "alpha_idx"]), lofo_idx


def export_primary_curves_csv(curves, path: Path):
    rows = []
    for f in FAMILIES:
        for m in METHODS11:
            mat = curves[(f, m)]
            seeds = ["42", "43", "44"] if len(mat) == 3 else ["fixed"]
            for si, sd in enumerate(seeds):
                for ai, a in enumerate(ALPHA):
                    j, fp, w = mat[si, ai]
                    rows.append((f, m, sd, float(a), float(j), float(fp), float(w)))
    df = pd.DataFrame(rows, columns=["family", "method", "seed", "alpha", "JDR", "FPR", "WFR"])
    df.to_csv(path, index=False)
    print(f"Wrote {path.name}: {len(df)} rows", flush=True)


def compute_swat_all7_30ep(lofo_folds_df: pd.DataFrame):
    """Recompute SWaT Table S10 Panel A (mu=0 grouped) and Panel B (mu=0.5 7-view dual-cost)
    using 30-epoch TranAD/MTGFlow/D3R test_best.npz on SWaT."""
    swat_dir = EXP / "D4_data_repair_20261202/swat"
    ev = np.load(swat_dir / "evaluation_only.npz", allow_pickle=False)
    E_all, N_all, root_all = ev["E"].astype(bool), ev["N"].astype(bool), ev["root"].astype(bool)
    T = len(E_all)

    # Load common valid mask and 1-2 ep vs 30-ep SWaT COMMON_VALID_METRICS
    s1 = pd.read_csv(swat_dir / "COMMON_VALID_METRICS.csv")
    s2 = pd.read_csv(swat_dir / "s41_production/COMMON_VALID_METRICS.csv")
    sw = pd.concat([s1, s2], ignore_index=True)
    sw["method_norm"] = sw["method"].replace({"RARE": "Full"})

    # Compute exact common mask per view & substitute 30ep neural fire arrays
    ext_valid = np.ones(T, bool)
    for m in ("TranAD", "Domain-BOCPD", "MTGFlow", "D3R"):
        with np.load(swat_dir / "detectors" / m / "test.npz", allow_pickle=False) as z:
            ext_valid &= z["available"]

    fires_30 = {}
    for m in e30.NEURAL_METHODS:
        with np.load(NB30 / "runs/SWaT/SWaT" / m / "test_best.npz", allow_pickle=False) as z:
            fires_30[m] = z["fire"]

    views = ["nsigma", "recovered_itransformer", "recovered_fedformer", "AERCA", "GVAR", "causalrca", "CrGSTA"]
    new_neural_rows = []
    swat_alpha0525_counts = {}
    ai_0525 = int(np.argmin(np.abs(ALPHA - 0.0525073315)))

    for v in views:
        group = swat_dir if v in ("nsigma", "recovered_itransformer", "recovered_fedformer") else swat_dir / "s41_production"
        with np.load(group / v / "rank_score.npz", allow_pickle=False) as z:
            top = z["top3_test"]
        # Use seed 42 availability (identical common mask across seeds)
        hist_dir = group / "gate_runs" / v / "historical" / "seed_42"
        r55_dir = group / "gate_runs" / v / "r55" / "seed_42"
        with np.load(hist_dir / "availability.npz", allow_pickle=False) as za, \
             np.load(r55_dir / "availability.npz", allow_pickle=False) as zr:
            valid = za["available"] & (top >= 0).all(axis=1)
            common = valid & ext_valid & zr["available"]
        hit_all = np.zeros(T, bool)
        hit_all[valid] = np.take_along_axis(root_all[valid], top[valid], axis=1).any(axis=1)
        E, N, hit = E_all[common], N_all[common], hit_all[common]
        fn, nn = int(E.sum()), int(N.sum())
        assert fn == 1544 and nn == 39494, (v, fn, nn)

        for m in e30.NEURAL_METHODS:
            act = fires_30[m][:, common]
            cf = act[:, E & hit].sum(1)
            wf = act[:, E & ~hit].sum(1)
            nf = act[:, N].sum(1)
            if v == "nsigma":
                swat_alpha0525_counts[m] = dict(
                    normal_fire=int(nf[ai_0525]),
                    normal_total=nn,
                    normal_pct=float(100.0 * nf[ai_0525] / nn),
                    fault_fire=int((cf + wf)[ai_0525]),
                    nsigma_correct=int(cf[ai_0525]),
                )
            if v == "CrGSTA" and m == "TranAD":
                swat_alpha0525_counts["TranAD"]["crgsta_correct"] = int(cf[ai_0525])
            for ai, a in enumerate(ALPHA):
                new_neural_rows.append(dict(
                    view=v, method_norm=m, alpha=float(a),
                    jdr=float(cf[ai] / fn), fpr=float(nf[ai] / nn), wfr=float(wf[ai] / fn),
                ))

    # Also record BOCPD at alpha=0.0525 on SWaT
    bocpd_ex = sw[(sw["method_norm"] == "Domain-BOCPD") & (sw["view"] == "nsigma") & (sw["seed"] == 42) & np.isclose(sw["alpha"], ALPHA[ai_0525], atol=1e-12)]
    assert len(bocpd_ex) == 1
    swat_alpha0525_counts["Domain-BOCPD"] = dict(
        normal_fire=int(bocpd_ex["normal_fire"].iloc[0]),
        normal_total=39494,
        normal_pct=float(100.0 * bocpd_ex["normal_fire"].iloc[0] / 39494),
    )

    # Build complete 7-view x 9-method x 24-alpha table (averaging seeds for stochastic methods)
    non_neural = sw[~sw["method_norm"].isin(e30.NEURAL_METHODS) & sw["method_norm"].isin(METHODS9)].copy()
    non_neural["jdr"] = non_neural["correct_fault_fire"] / non_neural["this_mask_fault"]
    non_neural["fpr"] = non_neural["normal_fire"] / non_neural["this_mask_normal"]
    non_neural["wfr"] = non_neural["wrong_fault_fire"] / non_neural["this_mask_fault"]
    nn_avg = non_neural.groupby(["view", "method_norm", "alpha"], as_index=False)[["jdr", "fpr", "wfr"]].mean()
    sw_all = pd.concat([nn_avg, pd.DataFrame(new_neural_rows)], ignore_index=True)
    assert len(sw_all) == 7 * 9 * 24

    # Panel A retains the replay seeds so each seed selects its own envelope.
    seed_columns = ["view", "method_norm", "seed", "alpha", "jdr", "fpr"]
    neural = pd.DataFrame(new_neural_rows).assign(seed="fixed")
    seed_curves = pd.concat([non_neural[seed_columns], neural[seed_columns]], ignore_index=True)
    seed_curves = seed_curves.rename(columns={"method_norm": "method"})
    seed_curves["seed"] = seed_curves["seed"].astype(str)
    groupings = {
        "Primary three": views[:3],
        "Matched six": views[1:],
        "All seven": views,
    }
    fixed_levels = {0.5: 0.0525073315, 1.0: 0.0339621066}
    panel_a = []
    for grouping, members in groupings.items():
        grouped = seed_curves.loc[seed_curves["view"].isin(members)].groupby(
            ["method", "seed", "alpha"], as_index=False
        )[["jdr", "fpr"]].mean()
        for lam, alpha in fixed_levels.items():
            grouped["U"] = grouped["jdr"] - lam * grouped["fpr"]
            fixed = grouped.loc[np.isclose(grouped["alpha"], alpha, rtol=0, atol=TOL)]
            fixed = fixed.groupby("method")["U"].mean()
            envelopes = grouped.groupby(["method", "seed"])["U"].max().groupby("method").mean()
            best_external = envelopes.drop("Full").idxmax()
            panel_a.append(dict(
                grouping=grouping, lam=lam, fixed_alpha=alpha,
                full_fix=float(fixed["Full"]), rk_fix=1 + int((fixed > fixed["Full"] + TOL).sum()),
                full_env=float(envelopes["Full"]), rk_env=1 + int((envelopes > envelopes["Full"] + TOL).sum()),
                delta_ext_env=float(envelopes["Full"] - envelopes[best_external]),
                best_ext_env_name=str(best_external),
            ))

    # Panel B: dual-cost mu=0.5, lam in {0.5, 1.0} using 30ep 8-source non-SWaT LOFO alphas
    tfs = lofo_folds_df[
        (lofo_folds_df["rule"] == "usual_lofo")
        & (lofo_folds_df["target"] == "SWaT")
        & (lofo_folds_df["mu"] == 0.5)
        & (lofo_folds_df["lam"].isin([0.5, 1.0]))
        & (lofo_folds_df["method"].isin(METHODS9))
    ]
    alpha_map = {(r["lam"], r["method"]): float(r["alpha"]) for _, r in tfs.iterrows()}
    panel_b_rows = []
    for lam in (0.5, 1.0):
        # Per view
        view_mat = {}
        for v in views:
            row_u = {}
            for m in METHODS9:
                a = alpha_map[(lam, m)]
                r = sw_all[(sw_all["view"] == v) & (sw_all["method_norm"] == m) & np.isclose(sw_all["alpha"], a, atol=1e-12)]
                assert len(r) == 1
                row_u[m] = float(r["jdr"].iloc[0] - lam * r["fpr"].iloc[0] - 0.5 * r["wfr"].iloc[0])
            view_mat[v] = row_u
            ext = {k: val for k, val in row_u.items() if k != "Full"}
            best_m = max(ext, key=ext.get)
            rk = 1 + sum(val > row_u["Full"] + TOL for val in row_u.values())
            panel_b_rows.append(dict(lam=lam, row=v, **row_u, best_ext=best_m, best_ext_u=ext[best_m],
                                     delta_ext=row_u["Full"] - ext[best_m], rank=rk))
        # Groupings
        for gname, vlist in groupings.items():
            row_u = {m: float(np.mean([view_mat[v][m] for v in vlist])) for m in METHODS9}
            ext = {k: val for k, val in row_u.items() if k != "Full"}
            best_m = max(ext, key=ext.get)
            rk = 1 + sum(val > row_u["Full"] + TOL for val in row_u.values())
            panel_b_rows.append(dict(lam=lam, row=gname, **row_u, best_ext=best_m, best_ext_u=ext[best_m],
                                     delta_ext=row_u["Full"] - ext[best_m], rank=rk))

    return panel_a, pd.DataFrame(panel_b_rows), swat_alpha0525_counts, seed_curves


def main():
    base_curves, _, _ = sweep.read_curves()

    # 0. Sanity-verify use_30ep=False matches sweep.read_curves() to 2e-12
    orig_re = e30.build_all_neural_curves(use_30ep=False)
    for k, mat in orig_re.items():
        np.testing.assert_allclose(mat, base_curves[k], atol=2e-12, rtol=0)
    print("[PASS] Sanity check: use_30ep=False matches sweep.read_curves() to <= 2e-12", flush=True)

    # Build 30-epoch curves
    neural_30 = e30.build_all_neural_curves(use_30ep=True)
    curves_30 = dict(base_curves)
    curves_30.update(neural_30)
    export_primary_curves_csv(curves_30, OUT / "primary_9family_11method_curves_30ep.csv")

    # 1. 16-cost grid (FAULT_COST_GRID_30ep.csv) + verify vs macro_9family_30ep_16costs.csv
    grid16_rows = []
    pf_all = []
    for mu in MUS16:
        pf, _ = lofo_and_own_select(curves_30, FAMILIES, PRICES2, mu)
        pf_all.append(pf)
        for proto in ("own_envelope", "leave_one_family"):
            for lam in PRICES2:
                sub = pf[(pf["protocol"] == proto) & (pf["lam"] == lam)]
                means = sub.groupby("method")["U"].mean()
                best_ext = means[EXTERNAL].idxmax()
                best_ext_u = float(means[best_ext])
                for m in METHODS11:
                    grid16_rows.append(dict(
                        protocol=proto, **{"lambda": lam}, mu=mu, method=m,
                        U=float(means[m]), best_external=best_ext,
                        minus_best_external=float(means[m] - best_ext_u),
                    ))
    grid16_df = pd.DataFrame(grid16_rows)
    grid16_df.to_csv(OUT / "FAULT_COST_GRID_30ep.csv", index=False)

    # Cross-check against macro_9family_30ep_16costs.csv!
    ref30 = pd.read_csv(NB30 / "macro_9family_30ep_16costs.csv")
    mchk = grid16_df.merge(ref30, left_on=["protocol", "lambda", "mu", "method"],
                           right_on=["protocol", "lam", "mu", "method"], validate="one_to_one")
    assert len(mchk) == len(grid16_df), (len(mchk), len(grid16_df))
    np.testing.assert_allclose(mchk["U"], mchk["U_30ep"], atol=2e-12, rtol=0)
    print(f"[PASS] All {len(mchk)} cells of FAULT_COST_GRID_30ep match macro_9family_30ep_16costs.csv to <= 2e-12!", flush=True)

    # Save per-family matrix & stratifications for mu in [0, 0.3, 0.5, 1.0]
    pf_cat = pd.concat(pf_all, ignore_index=True)
    pf_sub = pf_cat[pf_cat["mu"].isin([0.0, 0.3, 0.5, 1.0])].copy()
    pf_sub[["protocol", "lam", "mu", "family", "method", "U"]].to_csv(OUT / "revised_per_family_matrix_30ep.csv", index=False)

    strat_rows = []
    for (proto, lam, mu), grp in pf_sub.groupby(["protocol", "lam", "mu"]):
        piv = grp.pivot(index="family", columns="method", values="U")
        for sname, flist in [("macro_9", FAMILIES), ("strict_4", STRICT4), ("offline_5", OFFLINE5), ("software_6", SOFT6)]:
            sub_m = piv.loc[flist].mean()
            best_ext = sub_m[EXTERNAL].idxmax()
            best_ext_u = float(sub_m[best_ext])
            for m in METHODS11:
                strat_rows.append(dict(
                    protocol=proto, lam=lam, mu=mu, stratum=sname, method=m,
                    U=float(sub_m[m]), best_external=best_ext,
                    minus_best_external=float(sub_m[m] - best_ext_u),
                ))
    pd.DataFrame(strat_rows).to_csv(OUT / "revised_stratifications_30ep.csv", index=False)

    # 2. Paired statistics (Table S1 & Fig. 4a) across ALL 8 mu values
    paired_rows = []
    summary_rows = []
    for proto in ("own_envelope", "leave_one_family"):
        for mu in MUS16:
            g = pf_cat[(pf_cat["protocol"] == proto) & (pf_cat["mu"] == mu)]
            block = []
            for j, m in enumerate(EXTERNAL):
                for i, lam in enumerate(PRICES2):
                    frame = g[g["lam"] == lam].pivot(index="family", columns="method", values="U").sort_index()
                    delta = (frame["Full"] - frame[m]).to_numpy()
                    p_raw, stat, k = exact_wilcoxon_test(delta)
                    low, high = paired_bootstrap_ci(delta, seed=20260819 + 2 * j + i, n_resamples=10_000)
                    block.append(dict(
                        panel="revised_30ep", protocol=proto, mu=mu, lambda_price=lam, baseline=m,
                        n_families=len(frame), nonzero_pairs=k,
                        wins=int(np.sum(delta > TOL)), losses=int(np.sum(delta < -TOL)),
                        ties=int(np.sum(np.abs(delta) <= TOL)),
                        mean_delta=float(delta.mean()), median_delta=float(np.median(delta)),
                        marginal_pct_bootstrap_low=float(low), marginal_pct_bootstrap_high=float(high),
                        statistic=stat, raw_p=p_raw, raw_p_resolution_lower_bound=2.0 / (2 ** k) if k else 1.0,
                    ))
            adj = holm_adjust([r["raw_p"] for r in block])
            for r, p_adj in zip(block, adj):
                r["holm_p_16"] = float(p_adj)
            paired_rows.extend(block)
            for lam in PRICES2:
                frame = g[g["lam"] == lam].pivot(index="family", columns="method", values="U")
                ext = frame[EXTERNAL].mean().idxmax()
                row = next(r for r in block if r["lambda_price"] == lam and r["baseline"] == ext)
                summary_rows.append(dict(
                    protocol=proto, mu=mu, lambda_price=lam, Full=float(frame["Full"].mean()),
                    macro_best_external=ext, external_value=float(frame[ext].mean()),
                    absolute_advantage=row["mean_delta"],
                    wins_vs_rival=row["wins"], losses_vs_rival=row["losses"], ties_vs_rival=row["ties"],
                    raw_p_vs_rival=row["raw_p"], holm_p_vs_rival=row["holm_p_16"],
                    min_raw_p_16=min(r["raw_p"] for r in block),
                    min_holm_16=min(adj),
                ))
    stats_df = pd.DataFrame(paired_rows)
    stats_sum = pd.DataFrame(summary_rows)
    stats_df.to_csv(OUT / "stats_pairs_30ep.csv", index=False)
    stats_sum.to_csv(OUT / "stats_summary_30ep.csv", index=False)
    print(f"[PASS] Computed {len(stats_df)} paired Wilcoxon+Holm+Bootstrap rows", flush=True)

    # 3. 61-price lambda sweep + single-family omissions + fixed-orig-alpha GAIA omission + repriced mu=0 levels (Table S2 & Fig. 3c-d)
    grid61_rows = []
    fixed_gaia_counts = {}
    for mu in [0.0, 0.3, 0.5]:
        # First compute 9-family full sweep and record 8-source LOFO alpha selections
        full9_sel_alpha = {}
        full9_per_fam = []
        for m in METHODS11:
            mean_rates = {f: curves_30[(f, m)].mean(axis=0) for f in FAMILIES}
            for f in FAMILIES:
                trial = curves_30[(f, m)]
                vals = trial[None, :, :, 0] - PRICES61[:, None, None] * trial[None, :, :, 1] - mu * trial[None, :, :, 2]
                own = vals.max(axis=2).mean(axis=1)
                train = np.mean([mean_rates[g] for g in FAMILIES if g != f], axis=0)
                tu = train[None, :, 0] - PRICES61[:, None] * train[None, :, 1] - mu * train[None, :, 2]
                tied = tu >= tu.max(axis=1, keepdims=True) - TOL
                sel_ix = np.where(tied, train[None, :, 1], np.inf).argmin(axis=1)
                applied = mean_rates[f][sel_ix]
                trans = applied[:, 0] - PRICES61 * applied[:, 1] - mu * applied[:, 2]
                full9_sel_alpha[(f, m)] = trans
                for pr, ov, tv in zip(PRICES61, own, trans):
                    full9_per_fam.append((f, m, float(pr), "own_envelope", float(ov)))
                    full9_per_fam.append((f, m, float(pr), "leave_one_family", float(tv)))

        # Fixed original 8-source LOFO alpha omitting GAIA
        df_f9 = pd.DataFrame(full9_per_fam, columns=["family", "method", "price", "protocol", "U"])
        sub_ng_fix = df_f9[(df_f9["protocol"] == "leave_one_family") & (df_f9["family"] != "GAIA")]
        piv_ng_fix = sub_ng_fix.groupby(["price", "method"])["U"].mean().unstack("method")
        fixed_gaia_counts[str(mu)] = int((piv_ng_fix["Full"] - piv_ng_fix[EXTERNAL].max(axis=1) > TOL).sum())

        for excluded in ["none", *FAMILIES]:
            inc = [f for f in FAMILIES if f != excluded]
            if excluded == "none":
                frame = df_f9
            else:
                erows = []
                for m in METHODS11:
                    mr = {f: curves_30[(f, m)].mean(axis=0) for f in inc}
                    for f in inc:
                        tr = curves_30[(f, m)]
                        vals = tr[None, :, :, 0] - PRICES61[:, None, None] * tr[None, :, :, 1] - mu * tr[None, :, :, 2]
                        own = vals.max(axis=2).mean(axis=1)
                        train = np.mean([mr[g] for g in inc if g != f], axis=0)
                        tu = train[None, :, 0] - PRICES61[:, None] * train[None, :, 1] - mu * train[None, :, 2]
                        tied = tu >= tu.max(axis=1, keepdims=True) - TOL
                        sel_ix = np.where(tied, train[None, :, 1], np.inf).argmin(axis=1)
                        ap = mr[f][sel_ix]
                        trans = ap[:, 0] - PRICES61 * ap[:, 1] - mu * ap[:, 2]
                        for pr, ov, tv in zip(PRICES61, own, trans):
                            erows.append((f, m, float(pr), "own_envelope", float(ov)))
                            erows.append((f, m, float(pr), "leave_one_family", float(tv)))
                frame = pd.DataFrame(erows, columns=["family", "method", "price", "protocol", "U"])
            for (proto, pr), grp in frame.groupby(["protocol", "price"]):
                pf_m = grp.pivot(index="family", columns="method", values="U")
                means = pf_m.mean()
                ext = means[EXTERNAL]
                rival = ext.idxmax()
                grid61_rows.append(dict(
                    excluded=excluded, mu=mu, protocol=proto, price=pr,
                    Full=float(means["Full"]), HG=float(means["H&G"]),
                    best_external=rival, external_U=float(ext.max()),
                    full_minus_external=float(means["Full"] - ext.max()),
                    full_minus_HG=float(means["Full"] - means["H&G"]),
                    full_rank_11=1 + int((means > means["Full"] + TOL).sum()),
                ))
    grid61_df = pd.DataFrame(grid61_rows)
    grid61_df.to_csv(OUT / "grid_scores_30ep.csv", index=False)

    # Repriced frozen mu=0 LOFO levels (Table S2 Panel B)
    _, lofo_mu0_idx = lofo_and_own_select(curves_30, FAMILIES, PRICES2, 0.0)
    reprice_rows = []
    for lam in PRICES2:
        for mu in MUS16[1:]:  # 14 positive mu
            m_u = {}
            for m in METHODS11:
                vals = []
                for f in FAMILIES:
                    ai = lofo_mu0_idx[(f, m, lam)]
                    r = curves_30[(f, m)].mean(axis=0)[ai]
                    vals.append(float(r[0] - lam * r[1] - mu * r[2]))
                m_u[m] = float(np.mean(vals))
            best_ext = max(EXTERNAL, key=lambda k: m_u[k])
            reprice_rows.append(dict(
                lam=lam, mu=mu, Full=m_u["Full"], best_ext=best_ext, best_ext_u=m_u[best_ext],
                delta_ext=m_u["Full"] - m_u[best_ext], delta_hg=m_u["Full"] - m_u["H&G"],
            ))
    reprice_df = pd.DataFrame(reprice_rows)
    reprice_df.to_csv(OUT / "table_s2_panelB_repriced_mu0_30ep.csv", index=False)

    # 4. Matched-FPR & nominal-vs-realized FPR (Table S7)
    mf_fam, mf_mac, nom_df = compute_matched_fpr(curves_30)
    mf_fam.to_csv(OUT / "revised_matched_fpr_family_30ep.csv", index=False)
    mf_mac.to_csv(OUT / "revised_matched_fpr_macro_30ep.csv", index=False)
    nom_df.to_csv(OUT / "revised_nominal_vs_realized_fpr_30ep.csv", index=False)

    # 5. Industrial-only transfer (Table S9) & Software-only transfer (Table S13)
    avg_rates = {k: v.mean(axis=0) for k, v in curves_30.items()}
    t_rows = []
    for mu in MUS16:
        for lam in PRICES2:
            for m in METHODS11:
                for target in FAMILIES:
                    for rule_name, allowed in [("usual_lofo", FAMILIES), ("two_testbeds", IND2)]:
                        donors = [f for f in allowed if f != target]
                        src = np.mean([avg_rates[(f, m)] for f in donors], axis=0)
                        tu = src[:, 0] - lam * src[:, 1] - mu * src[:, 2]
                        tied = np.flatnonzero(tu >= tu.max() - TOL)
                        ix = int(min(tied, key=lambda j: (src[j, 1], ALPHA[j])))
                        jdr, fpr, wfr = avg_rates[(target, m)][ix]
                        t_rows.append(dict(
                            rule=rule_name, target=target, donors="|".join(donors),
                            method=m, lam=lam, mu=mu, alpha=float(ALPHA[ix]),
                            JDR=float(jdr), FPR=float(fpr), WFR=float(wfr),
                            U=float(jdr - lam * fpr - mu * wfr),
                        ))
    t_df = pd.DataFrame(t_rows)
    t_df.to_csv(OUT / "TRANSFER_FOLDS_30ep.csv", index=False)

    subsets = [
        ("usual_eight_to_nine", t_df[t_df.rule == "usual_lofo"]),
        ("usual_eight_scoring_same_seven", t_df[(t_df.rule == "usual_lofo") & ~t_df.target.isin(IND2)]),
        ("two_testbeds_to_other_seven", t_df[(t_df.rule == "two_testbeds") & ~t_df.target.isin(IND2)]),
        ("testbed_donors_to_nine", t_df[t_df.rule == "two_testbeds"]),
        ("testbed_to_other_testbed", t_df[(t_df.rule == "two_testbeds") & t_df.target.isin(IND2)]),
    ]
    tsum_rows = []
    for tag, sub in subsets:
        piv = sub.groupby(["lam", "mu", "method"])["U"].mean().unstack("method")
        for (lam, mu), row in piv.iterrows():
            ext = row[EXTERNAL]
            tsum_rows.append(dict(
                panel=tag, targets=int(sub.target.nunique()), lam=lam, mu=mu,
                full=float(row["Full"]), hg=float(row["H&G"]),
                best_external=ext.idxmax(), best_external_u=float(ext.max()),
                full_minus_external=float(row["Full"] - ext.max()),
                full_minus_hg=float(row["Full"] - row["H&G"]),
            ))
    tsum_df = pd.DataFrame(tsum_rows)
    tsum_df.to_csv(OUT / "TRANSFER_SUMMARY_30ep.csv", index=False)

    # Software-only transfer (5 -> 6) & Table S2 Panel C (4 strata across 14 positive mu)
    sw5_rows = []
    for mu in MUS16:
        for lam in PRICES2:
            for m in METHODS11:
                for target in SOFT6:
                    donors = [f for f in SOFT6 if f != target]
                    src = np.mean([avg_rates[(f, m)] for f in donors], axis=0)
                    tu = src[:, 0] - lam * src[:, 1] - mu * src[:, 2]
                    tied = np.flatnonzero(tu >= tu.max() - TOL)
                    ix = int(min(tied, key=lambda j: (src[j, 1], ALPHA[j])))
                    jdr, fpr, wfr = avg_rates[(target, m)][ix]
                    sw5_rows.append(dict(
                        source_count=5, target=target, method=m, lam=lam, mu=mu, alpha=float(ALPHA[ix]),
                        U=float(jdr - lam * fpr - mu * wfr),
                    ))
    sw5_df = pd.DataFrame(sw5_rows)
    sw5_df.to_csv(OUT / "software5_folds_30ep.csv", index=False)

    # Build Table S2 Panel C (14 positive-mu equal-weight summary across 4 strata)
    lofo8 = t_df[(t_df.rule == "usual_lofo") & (t_df.mu > 0)]
    sw5_pos = sw5_df[sw5_df.mu > 0]
    panel_c_rows = []
    for label, sub_df, scopes in [
        ("Macro-9 (8->9)", lofo8, [("Full+8 ext.", METHODS9), ("All 11", METHODS11)]),
        ("Strict-4 (8->4)", lofo8[lofo8.target.isin(STRICT4)], [("Full+8 ext.", METHODS9), ("All 11", METHODS11)]),
        ("Soft.-6 (8->6)", lofo8[lofo8.target.isin(SOFT6)], [("Full+8 ext.", METHODS9)]),
        ("Soft.-6 (5->6)", sw5_pos, [("Full+8 ext.", METHODS9)]),
    ]:
        piv = sub_df.groupby(["lam", "mu", "method"])["U"].mean().unstack("method")
        for s_lbl, mlist in scopes:
            blk = piv[mlist]
            best_row = blk.max(axis=1)
            gaps = best_row.to_numpy()[:, None] - blk.to_numpy()
            gaps_df = pd.DataFrame(gaps, index=blk.index, columns=blk.columns)
            # Ranks per cost
            ranks = blk.rank(axis=1, ascending=False, method="min")
            wins = (blk.ge(best_row - TOL, axis=0)).sum(axis=0)
            means_14 = blk.mean(axis=0)
            max_gaps = gaps_df.max(axis=0)
            # Top 2 non-Full comparators by mean
            others = [m for m in mlist if m != "Full"]
            top2 = sorted(others, key=lambda x: -means_14[x])[:2]
            panel_c_rows.append(dict(
                stratum=label, scope=s_lbl,
                full_mean=float(means_14["Full"]),
                full_mean_rk=float(ranks["Full"].mean()),
                full_worst_rk=int(ranks["Full"].max()),
                full_max_gap=float(max_gaps["Full"]),
                full_wins=int(wins["Full"]),
                comp1=top2[0], comp1_mean=float(means_14[top2[0]]), comp1_gap=float(max_gaps[top2[0]]), comp1_wins=int(wins[top2[0]]),
                comp2=top2[1], comp2_mean=float(means_14[top2[1]]), comp2_gap=float(max_gaps[top2[1]]), comp2_wins=int(wins[top2[1]]),
                ext_max_gap_min=float(max_gaps[others].min()),
                ext_max_gap_max=float(max_gaps[others].max()),
                ext_max_gap_min_m=str(max_gaps[others].idxmin()),
                ext_max_gap_max_m=str(max_gaps[others].idxmax()),
            ))
    pd.DataFrame(panel_c_rows).to_csv(OUT / "table_s2_panelC_30ep.csv", index=False)

    # 6. SWaT all-7 views (Table S10 Panel A & B + alpha=0.0525 counts)
    swat_pa, swat_pb, swat_0525, seed_curves = compute_swat_all7_30ep(t_df)
    seed_curves.to_csv(OUT / "swat_panelA_seed_curves_30ep.csv", index=False)
    swat_pb.to_csv(OUT / "swat_dual_cost_30ep.csv", index=False)
    with open(OUT / "swat_panelA_and_0525_30ep.json", "w", encoding="utf-8") as fp:
        json.dump(dict(panel_a=swat_pa, alpha0525=swat_0525, fixed_gaia_61_counts=fixed_gaia_counts), fp, indent=2)

    # Print crisp audit summaries
    print("\n=== TABLE 3 (16-COST MACRO SUMMARY, 30ep) ===")
    for proto in ("own_envelope", "leave_one_family"):
        sub = grid16_df[(grid16_df.protocol == proto) & (grid16_df.method == "Full")]
        pos = sub[sub.mu > 0]
        print(f"  {proto}: pos-mu wins vs 8 ext = {(pos.minus_best_external > TOL).sum()}/14 (all 16: {(sub.minus_best_external > TOL).sum()}/16)")

    print("\n=== TABLE S1 MIN HOLM p BY (protocol, mu) ===")
    print(stats_sum.groupby(["protocol", "mu"])[["min_raw_p_16", "min_holm_16"]].min().to_string())

    print("\n=== TABLE S2 61-PRICE SWEEP COUNTS (none vs GAIA) ===")
    g61c = (grid61_df.assign(w_ext=grid61_df.full_minus_external > TOL, w_hg=grid61_df.full_minus_HG > TOL, r1=grid61_df.full_rank_11 == 1)
            .groupby(["mu", "protocol", "excluded"])[["w_ext", "w_hg", "r1"]].sum().reset_index())
    print(g61c[g61c.excluded.isin(["none", "GAIA"])].to_string(index=False))
    print("  Fixed original 8-source alpha w/o GAIA:", fixed_gaia_counts)

    print("\n=== TABLE S2 PANEL B REPRICED mu=0 WINS ===")
    print(f"  Wins vs 8 ext: {(reprice_df.delta_ext > TOL).sum()}/14")
    print(reprice_df.to_string(index=False))

    print("\n=== TABLE S2 PANEL C ===")
    print(pd.DataFrame(panel_c_rows).to_string(index=False))

    print("\n=== TABLE S9 INDUSTRIAL TRANSFER ===")
    for tag, grp in tsum_df.groupby("panel"):
        pos = grp[grp.mu > 0]
        r05 = grp[(grp.lam == 0.5) & (grp.mu == 0.5)].iloc[0]
        r10 = grp[(grp.lam == 1.0) & (grp.mu == 0.5)].iloc[0]
        print(f"  {tag:32s}: ext={(pos.full_minus_external>TOL).sum()}/14 hg={(pos.full_minus_hg>TOL).sum()}/14 | 0.5: {r05.full:.4f} ({r05.full_minus_external:+.4f} {r05.best_external}) | 1.0: {r10.full:.4f} ({r10.full_minus_external:+.4f} {r10.best_external})")

    print("\n=== TABLE S13 SOFTWARE TRANSFER (30ep PRIMARY) ===")
    for lbl, sub in [("8->9", lofo8), ("8->6", lofo8[lofo8.target.isin(SOFT6)]), ("5->6", sw5_pos)]:
        piv = sub.groupby(["lam", "mu", "method"])["U"].mean().unstack("method")
        wins = (piv["Full"] > piv[EXTERNAL].max(axis=1) + TOL).sum()
        for lam in (0.5, 1.0):
            r = piv.loc[(lam, 0.5)]
            be = r[EXTERNAL].idxmax()
            print(f"  {lbl} ({wins}/14) lam={lam}: Full={r['Full']:.4f}, best={be} ({r[be]:.4f})")

    print("\n=== TABLE S10 SWaT 30ep PANEL A & 0.0525 COUNTS ===")
    print(json.dumps(swat_pa, indent=2))
    print(json.dumps(swat_0525, indent=2))
    print("\n=== TABLE S10 SWaT 30ep PANEL B ===")
    print(swat_pb[["lam", "row", "Full", "best_ext", "best_ext_u", "delta_ext", "rank", "TranAD", "Domain-BOCPD"]].to_string(index=False))

    print("\n=== ALL 01_curves_and_macro_30ep DONE ===", flush=True)


if __name__ == "__main__":
    main()
