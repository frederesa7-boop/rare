"""Round17 analyzer: score-to-fire diagnosis over the exported per-timestep timeline.

Everything here is OFFLINE post-processing of run_round17_export_timeline.py outputs.
The single trained envelope per context is shared by all rule variants, so every
difference between variants is attributable to fusion/trigger logic only.

Rule variants (candidate masks, all normal-only calibrated):
- R0-original          exported candidate (sanity-rebuilt from flags and cross-checked)
- REF-ratio-strong     ratio_strong only (NRA-Net-Q-like reference)
- V1-no-dup-vote       one vote per modality; ratio_ultra | morph_ultra(per-head) | votes>=2
- V2-global-cal        V1 but morphology flags re-calibrated GLOBALLY on morph_score
- V2B                  V2 | ratio_strong        (keeps Q behavior)
- V2C                  V2 | morph_strong_global (morphology standalone at global strong)
- V3-post-fusion       per-channel empirical-tail evidence -> fused evidence -> single tau
                       (+ ultra escape = ratio_ultra | morph_ultra_global)

Availability guard: if fewer than 2 modalities are available (ratio/raw/head/morph),
every variant falls back to ratio_strong (flagged `guarded`).

Metrics replicate online_protocol.jdl_cells semantics exactly (valid = E|N).

Outputs under results/analysis/:
  r17_rules_detail.csv / r17_rules_by_family.csv / r17_rules_macro.csv
  r17_fpr_decomposition.csv
  r17_fp_attribution.csv
  r17_sweep_deploy.csv / r17_sweep_oracle.csv
  r17_oracles.csv
  r17_distributions.csv / r17_drift_pvalues.csv
  r17_hit_conditional.csv / r17_hit_survival.csv
  r17_incident_structure.csv / r17_fp_time_structure.csv
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TIMELINE = RESULTS / "timeline"
ANA = RESULTS / "analysis"

KS = (1, 3, 5, 10)
Q_GRID = (0.80, 0.90, 0.95, 0.97, 0.98, 0.985, 0.99, 0.995, 0.997, 0.999, 0.9995)
RATE_GRID = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75)
CALLS_TARGETS = (50.0, 100.0, 200.0)   # per 1k, boss primary <=100
FPR_TARGETS = (0.01, 0.05, 0.10)
CHANNELS = ("ratio_score", "raw_score", "morph_score", "head_score", "fused_z_max", "fused_evidence")
ANOM_CHANNELS = ("ratio_score", "raw_score", "morph_score")
MIN_CAL_FUSE = 30
EPS = 1e-12


# ---------------------------------------------------------------- io helpers
def write_csv(path: Path, rows: list[dict]) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def load_stream(path: Path) -> dict | None:
    try:
        z = np.load(path, allow_pickle=True)
        meta = json.loads(str(z["meta_json"]))
        d = {k: z[k] for k in z.files if k != "meta_json"}
        d["meta"] = meta
        return d
    except Exception as exc:
        print(f"[WARN] cannot load {path.name}: {exc}")
        return None


# ------------------------------------------------- production post-processing
# verbatim copies of adapters.nra_net_gate causal functions (kept import-free)
def hold_refractory_causal(candidate: np.ndarray, hold: int) -> np.ndarray:
    candidate = np.asarray(candidate, dtype=bool)
    out = np.zeros(len(candidate), dtype=bool)
    refr = 0
    for t in range(len(candidate)):
        if refr > 0:
            refr -= 1
        elif candidate[t]:
            out[t] = True
            refr = int(hold)
    return out


def burst_refractory_causal(candidate: np.ndarray, burst: int, refractory: int = 0) -> np.ndarray:
    candidate = np.asarray(candidate, dtype=bool)
    B, R = int(burst), int(refractory)
    if B <= 1 and R <= 0:
        return candidate.copy()
    out = np.zeros(len(candidate), dtype=bool)
    burst_left = cool = 0
    for t, v in enumerate(candidate):
        if burst_left > 0:
            out[t] = True
            burst_left -= 1
            if burst_left == 0:
                cool = max(R, 0)
            continue
        if cool > 0:
            cool -= 1
            continue
        if v:
            out[t] = True
            burst_left = max(B - 1, 0)
            if burst_left == 0:
                cool = max(R, 0)
    return out


# ---------------------------------------------------------------- metrics
def incidents_of(E: np.ndarray) -> list[tuple[int, int]]:
    E = np.asarray(E, bool)
    out, start = [], None
    for i, v in enumerate(E):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(E) - 1))
    return out


def jdl_from_mask(fired: np.ndarray, hit: np.ndarray, E: np.ndarray, N: np.ndarray) -> dict:
    fired, hit = np.asarray(fired, bool), np.asarray(hit, bool)
    fe = fired & E
    miss = int((fe & ~hit).sum())
    tp = int((fe & hit).sum())
    fp = int((fired & N).sum()) + miss
    fn = int((E & ~fired).sum()) + miss
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return dict(tp=tp, fp=fp, fn=fn, f1=f1)


def mask_metrics(s: dict, mask: np.ndarray) -> dict:
    E, N = s["E"], s["N"]
    valid = E | N
    fired = np.asarray(mask, bool) & valid
    n_valid, n_e, n_n, n_f = int(valid.sum()), int(E.sum()), int(N.sum()), int(fired.sum())
    row = dict(
        n_fire=n_f,
        calls_per_1k=1000.0 * n_f / n_valid if n_valid else 0.0,
        fpr_N=int((fired & N).sum()) / n_n if n_n else 0.0,
        trigger_recall_E=int((fired & E).sum()) / n_e if n_e else 0.0,
    )
    for k in KS:
        cells = jdl_from_mask(fired, s[f"hit{k}"], E, N)
        row[f"jdl_f1_at_{k}"] = cells["f1"]
        if k == 3:
            row["useful_E_at_3"] = cells["tp"] / n_e if n_e else 0.0
            row["call_precision_at_3"] = cells["tp"] / n_f if n_f else 0.0
    # incident coverage (fired & hit3 inside each incident)
    incs = incidents_of(E)
    if incs:
        h3 = s["hit3"]
        cov = sum(int((fired[a:b + 1] & h3[a:b + 1]).any()) for a, b in incs)
        row["incident_coverage"] = cov / len(incs)
        row["n_incidents"] = len(incs)
    else:
        row["incident_coverage"] = np.nan
        row["n_incidents"] = 0
    return row


# ------------------------------------------------------------ rule variants
def global_morph_flags(s: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Post-aggregation (global) calibration of morph_score on the cal slice."""
    meta = s["meta"]
    a, b = int(meta["a"]), int(meta["b"])
    ms = np.asarray(s["morph_score"], np.float64)
    cal = ms[a:b]
    cal = cal[np.isfinite(cal)]
    T = len(ms)
    if len(cal) < 8:
        z = np.zeros(T, bool)
        return z, z, z, dict(available=False)
    tau_c = max(float(np.quantile(cal, 0.99)), 1.0)
    tau_s = max(float(np.quantile(cal, 0.995)), 3.0)
    q_hi = float(np.quantile(cal, 0.9995))
    q75, q25 = np.quantile(cal, [0.75, 0.25])
    iqr = float(q75 - q25)
    if not np.isfinite(iqr) or iqr <= EPS:
        iqr = max(abs(q_hi) * 0.1, 1.0)
    tau_u = q_hi + 3.0 * iqr
    fin = np.isfinite(ms)
    return (fin & (ms > tau_c), fin & (ms > tau_s), fin & (ms > tau_u),
            dict(available=True, tau_c=tau_c, tau_s=tau_s, tau_u=tau_u))


def tail_evidence(score: np.ndarray, a: int, b: int) -> np.ndarray | None:
    """-log10 empirical tail probability wrt the normal calibration slice."""
    sc = np.asarray(score, np.float64)
    cal = np.sort(sc[a:b][np.isfinite(sc[a:b])])
    n = len(cal)
    if n < MIN_CAL_FUSE:
        return None
    e = np.zeros(len(sc), np.float64)
    fin = np.isfinite(sc)
    ge = n - np.searchsorted(cal, sc[fin], side="left")   # #cal >= s  (cal sorted asc)
    p = (1.0 + ge) / (n + 1.0)
    e[fin] = -np.log10(p)
    return e


def build_variants(s: dict) -> tuple[dict[str, np.ndarray], dict]:
    """Candidate masks BEFORE eval/finite masking; info dict on the side."""
    meta = s["meta"]
    a, b = int(meta["a"]), int(meta["b"])
    T = len(s["ratio_score"])
    f = {k: np.asarray(s[k], bool) for k in (
        "ratio_loose", "ratio_strong", "ratio_ultra", "raw_confirm", "raw_strong",
        "head_confirm", "head_strong", "morph_confirm", "morph_strong", "morph_ultra")}
    votes_named = f["ratio_loose"].astype(np.int64) + f["raw_confirm"] + f["head_confirm"]

    # original rule rebuilt from flags (sanity target: exported candidate)
    stream_votes = np.asarray(s["stream_votes"], np.int64)
    confirm_votes_re = (f["ratio_loose"].astype(np.int64) + f["raw_confirm"]
                        + f["head_confirm"] + f["morph_confirm"] + np.clip(stream_votes, 0, 2))
    r0 = (f["ratio_strong"] | f["morph_ultra"] | f["morph_strong"]
          | (f["ratio_loose"] & (f["raw_confirm"] | f["head_confirm"] | f["morph_confirm"]))
          | (f["morph_confirm"] & (confirm_votes_re >= 2)))

    mc_g, ms_g, mu_g, ginfo = global_morph_flags(s)

    v1_votes = votes_named + f["morph_confirm"]
    v1 = f["ratio_ultra"] | f["morph_ultra"] | (v1_votes >= 2)

    v2_votes = votes_named + mc_g
    v2 = f["ratio_ultra"] | mu_g | (v2_votes >= 2)
    v2b = v2 | f["ratio_strong"]
    v2c = v2 | ms_g

    # V3 post-fusion evidence
    ev = {}
    for c in ("ratio_score", "raw_score", "morph_score", "head_score"):
        e = tail_evidence(s[c], a, b)
        ev[c] = e
    anom = [ev[c] for c in ANOM_CHANNELS if ev[c] is not None]
    fused_ev = np.zeros(T, np.float64)
    if len(anom) >= 1:
        stack = np.vstack(anom)
        mx = stack.max(axis=0)
        agree = np.sort(stack, axis=0)[-2] if len(anom) >= 2 else np.zeros(T)
        util = np.minimum(mx, ev["head_score"]) if ev["head_score"] is not None else np.zeros(T)
        fused_ev = np.maximum(agree, util)
    cal_f = fused_ev[a:b]
    cal_f = cal_f[np.isfinite(cal_f)]
    tau_on = float(np.quantile(cal_f, 0.995)) if len(cal_f) >= 8 else np.inf
    ultra_escape = f["ratio_ultra"] | mu_g
    v3 = (fused_ev > tau_on) | ultra_escape

    # availability guard
    raw_avail = str(meta.get("raw_used", "")) == "True"
    head_avail = str(meta.get("head_available", "")) == "True"
    morph_avail = str(meta.get("morphology_available", "")) == "True"
    n_mod = 1 + int(raw_avail) + int(head_avail) + int(morph_avail)
    guarded = n_mod < 2
    variants = dict(
        R0_original=r0, REF_ratio_strong=f["ratio_strong"],
        V1_no_dup_vote=v1, V2_global_cal=v2, V2B_plus_ratio_strong=v2b,
        V2C_plus_morph_strong=v2c, V3_post_fusion=v3,
    )
    if guarded:
        for k in list(variants):
            if k != "R0_original":
                variants[k] = f["ratio_strong"].copy()
    info = dict(guarded=guarded, n_modalities=n_mod, fused_evidence=fused_ev,
                fused_tau_on=tau_on, global_morph=ginfo,
                variants_raw=variants,
                sanity_mismatch=float((r0 != np.asarray(s["candidate"], bool))[
                    (np.arange(T) >= b) & np.isfinite(s["ratio_score"])].mean()))
    return variants, info


# ------------------------------------------------------------------- passes
def finite_eval_mask(s: dict) -> np.ndarray:
    b = int(s["meta"]["b"])
    return (np.arange(len(s["ratio_score"])) >= b) & np.isfinite(np.asarray(s["ratio_score"], np.float64))


def pass_rules(s: dict, rows: list[dict], fpr_rows: list[dict], attr_rows: list[dict]) -> dict:
    meta = s["meta"]
    base = dict(dataset_family=meta["dataset_family"], dataset_name=meta.get("dataset_name", ""),
                ranker=meta.get("ranker_backbone", ""), stream_id=meta["stream_id"],
                panel=meta.get("panel", ""))
    a, b = int(meta["a"]), int(meta["b"])
    fe = finite_eval_mask(s)
    variants, info = build_variants(s)

    for name, cand in variants.items():
        cand_eval = cand & fe
        for pp, mask in (("raw", cand_eval),
                         ("hold5", hold_refractory_causal(cand_eval, 5)),
                         ("burst5_ref20", burst_refractory_causal(cand_eval, 5, 20) & fe)):
            rows.append({**base, "variant": name, "postproc": pp,
                         "guarded": info["guarded"], **mask_metrics(s, mask)})
        # FPR decomposition: counterfactual candidate rate on the cal slice vs test-normal
        cal_slice = cand[a:b] & np.isfinite(np.asarray(s["ratio_score"], np.float64))[a:b]
        n_cal = max(b - a, 1)
        testN = float((cand_eval & s["N"]).sum() / max(int(s["N"].sum()), 1))
        calr = float(cal_slice.sum() / n_cal)
        fpr_rows.append({**base, "variant": name, "cal_candidate_rate": calr,
                         "testN_candidate_rate": testN, "drift_excess": testN - calr})

    # FP attribution on R0 (deletion-marginal over clause groups)
    f = {k: np.asarray(s[k], bool) for k in (
        "ratio_strong", "ratio_loose", "raw_confirm", "head_confirm",
        "morph_confirm", "morph_strong", "morph_ultra")}
    g_ratio = f["ratio_strong"]
    g_morph = f["morph_confirm"]                       # == c2|c3|c5 collapsed
    g_loose = f["ratio_loose"] & (f["raw_confirm"] | f["head_confirm"] | f["morph_confirm"])
    full = (g_ratio | g_morph | g_loose) & fe
    N, E, h3 = s["N"], s["E"], s["hit3"]
    fp_full = int((full & N).sum())
    tp_full = int((full & E & h3).sum())
    for gname, keep in (("ratio_strong", g_morph | g_loose),
                        ("morph_any", g_ratio | g_loose),
                        ("ratio_loose_confirmed", g_ratio | g_morph)):
        rest = keep & fe
        attr_rows.append({**base, "clause": gname,
                          "fp_marginal": fp_full - int((rest & N).sum()),
                          "tp3_marginal": tp_full - int((rest & E & h3).sum()),
                          "fp_full": fp_full, "tp3_full": tp_full,
                          "exclusive_fp": int((full & N & ~rest).sum())})
    # morph exceedance level histogram on normal FPs
    lv = np.select([f["morph_ultra"], f["morph_strong"], f["morph_confirm"]],
                   [3, 2, 1], default=0)
    fpN = full & N
    for level, name in ((1, "confirm_only"), (2, "strong"), (3, "ultra")):
        attr_rows.append({**base, "clause": f"morph_level_{name}",
                          "fp_marginal": int((fpN & (lv == level)).sum()),
                          "tp3_marginal": int((full & E & h3 & (lv == level)).sum()),
                          "fp_full": fp_full, "tp3_full": tp_full, "exclusive_fp": ""})
    return info


def pass_sweep(s: dict, info: dict, dep_rows: list[dict], ora_rows: list[dict]) -> None:
    meta = s["meta"]
    base = dict(dataset_family=meta["dataset_family"], stream_id=meta["stream_id"],
                ranker=meta.get("ranker_backbone", ""))
    a, b = int(meta["a"]), int(meta["b"])
    fe = finite_eval_mask(s)
    valid = (s["E"] | s["N"])
    eval_pts = fe & valid
    for ch in CHANNELS:
        sc = info["fused_evidence"] if ch == "fused_evidence" else np.asarray(s[ch], np.float64)
        cal = sc[a:b]
        cal = cal[np.isfinite(cal)]
        if len(cal) < 8 or not np.isfinite(sc[eval_pts]).any():
            continue
        # deployment sweep: normal-only cal quantiles
        for q in Q_GRID:
            tau = float(np.quantile(cal, q))
            mask = np.isfinite(sc) & (sc > tau) & fe
            dep_rows.append({**base, "channel": ch, "mode": "deploy_cal_q", "q": q,
                             **mask_metrics(s, mask)})
        # oracle sweep: fire-rate grid on the eval region (labels used -> diagnostic only)
        se = sc.copy()
        se[~eval_pts] = np.nan
        fin_idx = np.where(np.isfinite(se))[0]
        if not len(fin_idx):
            continue
        order = fin_idx[np.lexsort((fin_idx, -se[fin_idx]))]
        n_eval = int(eval_pts.sum())
        for rate in RATE_GRID:
            M = max(int(round(rate * n_eval)), 1)
            mask = np.zeros(len(sc), bool)
            mask[order[:M]] = True
            ora_rows.append({**base, "channel": ch, "mode": "oracle_topM_rate", "q": rate,
                             **mask_metrics(s, mask)})


def pass_oracles(s: dict, info: dict, rows: list[dict]) -> None:
    meta = s["meta"]
    base = dict(dataset_family=meta["dataset_family"], stream_id=meta["stream_id"])
    fe = finite_eval_mask(s)
    E, N, h3 = s["E"], s["N"], s["hit3"]
    # RCA-aware oracle: fire exactly on useful points (ranker-fixed upper bound)
    useful = E & h3 & fe
    rows.append({**base, "oracle": "rca_aware_useful_points", **mask_metrics(s, useful)})
    # every-anomaly-point oracle (perfect detector, no RCA knowledge)
    rows.append({**base, "oracle": "all_event_points", **mask_metrics(s, E & fe)})


def pass_distributions(s: dict, info: dict, rows: list[dict],
                       pool: dict, hit_rows: list[dict], surv_rows: list[dict]) -> None:
    meta = s["meta"]
    fam = meta["dataset_family"]
    a, b = int(meta["a"]), int(meta["b"])
    fe = finite_eval_mask(s)
    E, N = s["E"] & fe, s["N"] & fe
    qs = (50, 90, 95, 99, 99.5, 99.9, 100)
    for ch in CHANNELS:
        sc = info["fused_evidence"] if ch == "fused_evidence" else np.asarray(s[ch], np.float64)
        cal = sc[a:b]
        cal = cal[np.isfinite(cal)]
        if len(cal) < 8:
            continue
        row = dict(dataset_family=fam, stream_id=meta["stream_id"], channel=ch, n_cal=len(cal))
        for split, m in (("cal_normal", None), ("test_normal", N), ("test_anomaly", E)):
            v = cal if m is None else sc[m]
            v = v[np.isfinite(v)]
            row[f"{split}_n"] = len(v)
            for q in qs:
                row[f"{split}_p{q}"] = float(np.percentile(v, q)) if len(v) else np.nan
        rows.append(row)
        # pooled cal-ECDF p-values (uniform if no drift)
        cals = np.sort(cal)
        n = len(cals)
        for split, m in (("test_normal", N), ("test_anomaly", E)):
            v = sc[m]
            v = v[np.isfinite(v)]
            if len(v):
                p = (1.0 + (n - np.searchsorted(cals, v, side="left"))) / (n + 1.0)
                pool[(fam, ch, split)].append(p)
        # conditional hit tables on anomaly points (rank bins within E)
        vE = sc[E]
        hE1, hE3 = s["hit1"][E], s["hit3"][E]
        fin = np.isfinite(vE)
        if fin.sum() >= 20:
            vE, hE1, hE3 = vE[fin], hE1[fin], hE3[fin]
            pct = vE.argsort().argsort() / max(len(vE) - 1, 1)   # 0..1 rank
            bins = ((0.99, 1.01, "top1"), (0.95, 0.99, "1-5"), (0.90, 0.95, "5-10"),
                    (0.80, 0.90, "10-20"), (0.50, 0.80, "20-50"), (-0.01, 0.50, "bottom50"))
            for lo, hi, name in bins:
                m = (pct >= lo) & (pct < hi)
                if m.sum():
                    hit_rows.append(dict(dataset_family=fam, stream_id=meta["stream_id"],
                                         channel=ch, bin=name, n=int(m.sum()),
                                         p_hit1=float(hE1[m].mean()), p_hit3=float(hE3[m].mean())))
            # survival: P(hit3 | score >= s-quantile)
            for q in (0.0, 0.5, 0.8, 0.9, 0.95, 0.99):
                m = pct >= q
                if m.sum():
                    surv_rows.append(dict(dataset_family=fam, stream_id=meta["stream_id"],
                                          channel=ch, min_rank=q, n=int(m.sum()),
                                          p_hit3=float(hE3[m].mean())))


def pass_structure(s: dict, info: dict, inc_rows: list[dict], fp_rows: list[dict]) -> None:
    meta = s["meta"]
    fam = meta["dataset_family"]
    fe = finite_eval_mask(s)
    E, N, h3 = s["E"], s["N"], s["hit3"]
    inc_id = np.asarray(s["incident_id"], np.int64)
    # incident-level useful structure
    for i in range(int(inc_id.max()) + 1):
        m = inc_id == i
        if not m.any():
            continue
        idx = np.where(m)[0]
        hits = np.where(h3[m])[0]
        inc_rows.append(dict(
            dataset_family=fam, stream_id=meta["stream_id"], incident=i,
            duration=int(m.sum()),
            n_hit3=int(h3[m].sum()),
            hit3_frac=float(h3[m].mean()),
            first_hit3_rel=float(hits[0] / max(m.sum() - 1, 1)) if len(hits) else np.nan,
            last_hit3_rel=float(hits[-1] / max(m.sum() - 1, 1)) if len(hits) else np.nan,
            start=int(idx[0]),
        ))
    # FP time structure for R0 candidate and key variants at deployment
    for vname, cand in info.get("_variants", {}).items():
        if vname not in ("R0_original", "V2_global_cal", "V3_post_fusion"):
            continue
        fpm = cand & fe & N
        if not fpm.any():
            fp_rows.append(dict(dataset_family=fam, stream_id=meta["stream_id"], variant=vname,
                                n_fp=0))
            continue
        # run lengths over time (E points break runs)
        runs, cur = [], 0
        for t in range(len(fpm)):
            if fpm[t]:
                cur += 1
            elif cur:
                runs.append(cur)
                cur = 0
        if cur:
            runs.append(cur)
        runs = np.asarray(runs)
        idx = np.where(fpm)[0]
        gaps = np.diff(idx)
        # concentration over 50 equal time blocks of the eval region
        b0 = int(meta["b"])
        T = len(fpm)
        blocks = np.linspace(b0, T, 51).astype(int)
        counts = np.array([fpm[blocks[i]:blocks[i + 1]].sum() for i in range(50)])
        top_share = float(np.sort(counts)[::-1][:5].sum() / max(counts.sum(), 1))
        # distance to nearest incident end (post-incident shadow)
        incs = incidents_of(E)
        shadow = 0
        if incs:
            ends = np.array([e for _, e in incs])
            for t in idx:
                d = t - ends[ends <= t]
                if len(d) and d.min() <= 60:
                    shadow += 1
        fp_rows.append(dict(
            dataset_family=fam, stream_id=meta["stream_id"], variant=vname,
            n_fp=int(fpm.sum()), n_runs=len(runs),
            mean_run=float(runs.mean()), max_run=int(runs.max()),
            frac_in_runs_ge5=float(runs[runs >= 5].sum() / runs.sum()),
            frac_in_runs_ge50=float(runs[runs >= 50].sum() / runs.sum()),
            median_gap=float(np.median(gaps)) if len(gaps) else np.nan,
            top5of50_block_share=top_share,
            post_incident_shadow_frac=float(shadow / max(fpm.sum(), 1)),
        ))


# ------------------------------------------------------------- aggregation
def summarize(rows: list[dict], keys: tuple[str, ...], metrics: tuple[str, ...]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(k, "") for k in keys)].append(r)
    out = []
    for key, vals in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        rec = {k: v for k, v in zip(keys, key)}
        rec["n"] = len(vals)
        for m in metrics:
            arr = np.asarray([float(v[m]) for v in vals
                              if str(v.get(m, "")) not in ("", "nan") and np.isfinite(float(v[m]))])
            rec[f"{m}_mean"] = float(arr.mean()) if len(arr) else ""
            rec[f"{m}_std"] = float(arr.std()) if len(arr) else ""
        out.append(rec)
    return out


def macro_over_families(fam_rows: list[dict], keys: tuple[str, ...], metrics: tuple[str, ...]) -> list[dict]:
    groups = defaultdict(list)
    for r in fam_rows:
        groups[tuple(r.get(k, "") for k in keys)].append(r)
    out = []
    for key, vals in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        rec = {k: v for k, v in zip(keys, key)}
        rec["n_families"] = len(vals)
        for m in metrics:
            arr = np.asarray([float(v[f"{m}_mean"]) for v in vals if str(v.get(f"{m}_mean", "")) != ""])
            rec[f"{m}_macro"] = float(arr.mean()) if len(arr) else ""
        out.append(rec)
    return out


METRICS = ("jdl_f1_at_1", "jdl_f1_at_3", "jdl_f1_at_5", "jdl_f1_at_10", "useful_E_at_3",
           "call_precision_at_3", "fpr_N", "calls_per_1k", "trigger_recall_E", "incident_coverage")


def psi(p_ref: np.ndarray, p_obs: np.ndarray, nbins: int = 10) -> float:
    edges = np.linspace(0, 1, nbins + 1)
    r = np.histogram(p_ref, bins=edges)[0] / max(len(p_ref), 1)
    o = np.histogram(p_obs, bins=edges)[0] / max(len(p_obs), 1)
    r = np.clip(r, 1e-6, None)
    o = np.clip(o, 1e-6, None)
    return float(((o - r) * np.log(o / r)).sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-streams", type=int, default=0, help="0 = all")
    args = parser.parse_args()

    t0 = time.time()
    paths = sorted(TIMELINE.glob("*.npz"))
    if args.max_streams:
        paths = paths[: args.max_streams]
    print(f"streams: {len(paths)}")

    rule_rows: list[dict] = []
    fpr_rows: list[dict] = []
    attr_rows: list[dict] = []
    dep_rows: list[dict] = []
    ora_rows: list[dict] = []
    oracle_rows: list[dict] = []
    dist_rows: list[dict] = []
    hit_rows: list[dict] = []
    surv_rows: list[dict] = []
    inc_rows: list[dict] = []
    fp_rows: list[dict] = []
    pool: dict = defaultdict(list)
    sanity: list[float] = []

    for i, p in enumerate(paths):
        s = load_stream(p)
        if s is None:
            continue
        info = pass_rules(s, rule_rows, fpr_rows, attr_rows)
        info["_variants"] = {k: v & finite_eval_mask(s)
                             for k, v in info["variants_raw"].items()}
        sanity.append(info["sanity_mismatch"])
        pass_sweep(s, info, dep_rows, ora_rows)
        pass_oracles(s, info, oracle_rows)
        pass_distributions(s, info, dist_rows, pool, hit_rows, surv_rows)
        pass_structure(s, info, inc_rows, fp_rows)
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(paths)} ({time.time() - t0:.0f}s)")

    ANA.mkdir(parents=True, exist_ok=True)
    write_csv(ANA / "r17_rules_detail.csv", rule_rows)
    fam = summarize(rule_rows, ("dataset_family", "variant", "postproc"), METRICS)
    write_csv(ANA / "r17_rules_by_family.csv", fam)
    write_csv(ANA / "r17_rules_macro.csv", macro_over_families(fam, ("variant", "postproc"), METRICS))

    write_csv(ANA / "r17_fpr_decomposition.csv", fpr_rows)
    write_csv(ANA / "r17_fpr_decomposition_by_family.csv",
              summarize(fpr_rows, ("dataset_family", "variant"),
                        ("cal_candidate_rate", "testN_candidate_rate", "drift_excess")))
    write_csv(ANA / "r17_fp_attribution.csv", attr_rows)

    write_csv(ANA / "r17_sweep_deploy.csv", dep_rows)
    write_csv(ANA / "r17_sweep_deploy_by_family.csv",
              summarize(dep_rows, ("dataset_family", "channel", "q"), METRICS))
    write_csv(ANA / "r17_sweep_oracle.csv", ora_rows)
    write_csv(ANA / "r17_sweep_oracle_by_family.csv",
              summarize(ora_rows, ("dataset_family", "channel", "q"), METRICS))
    write_csv(ANA / "r17_oracles.csv", oracle_rows)
    write_csv(ANA / "r17_oracles_by_family.csv",
              summarize(oracle_rows, ("dataset_family", "oracle"), METRICS))

    write_csv(ANA / "r17_distributions.csv", dist_rows)
    drift = []
    for (famname, ch, split), plist in sorted(pool.items()):
        pv = np.concatenate(plist)
        u = np.random.default_rng(0).uniform(size=200000)
        drift.append(dict(dataset_family=famname, channel=ch, split=split, n=len(pv),
                          frac_p_below_01=float((pv <= 0.01).mean()),
                          frac_p_below_05=float((pv <= 0.05).mean()),
                          median_p=float(np.median(pv)),
                          psi_vs_uniform=psi(u, pv)))
    write_csv(ANA / "r17_drift_pvalues.csv", drift)

    write_csv(ANA / "r17_hit_conditional.csv", hit_rows)
    write_csv(ANA / "r17_hit_conditional_by_family.csv",
              summarize(hit_rows, ("dataset_family", "channel", "bin"), ("p_hit1", "p_hit3", "n")))
    write_csv(ANA / "r17_hit_survival.csv", surv_rows)
    write_csv(ANA / "r17_hit_survival_by_family.csv",
              summarize(surv_rows, ("dataset_family", "channel", "min_rank"), ("p_hit3", "n")))

    write_csv(ANA / "r17_incident_structure.csv", inc_rows)
    write_csv(ANA / "r17_fp_time_structure.csv", fp_rows)
    write_csv(ANA / "r17_fp_time_structure_by_family.csv",
              summarize(fp_rows, ("dataset_family", "variant"),
                        ("n_fp", "mean_run", "frac_in_runs_ge5", "frac_in_runs_ge50",
                         "top5of50_block_share", "post_incident_shadow_frac")))

    print(f"\nsanity: mean R0-rebuild mismatch = {np.mean(sanity):.6f} (should be ~0)")
    print(f"wrote {ANA} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
