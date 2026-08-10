# -*- coding: utf-8 -*-
"""R34: UNIFIED calibration cleaning + pointwise capability rerun + new metrics
+ stream-clustered bootstrap CIs.

Resolves the manuscript TODO 'calibration cleaning asymmetry': baselines have
always trimmed their calibration pool (r26_eval.trim_cal: drop > med + 8*IQR),
while the PACE paths calibrated on the raw [a:b] slice.  Here EVERY PACE cal
consumer receives the same trimming, implemented by NaN-injection: calibration
-window values above the med+8*IQR bound are set to NaN in a copy of the
channel, which is exactly equivalent to trim_cal for every downstream user
(route_mask, conformal, ultra) because they all finite-filter the cal slice.
Test-region samples are untouched.

Everything else matches r32_ndu_pointwise.py (pointwise JDR@3, alpha grid FINE,
lambda grid 41pts, 11 families, main+pmab specs).  Baseline cells are expected
to REPRODUCE r32 exactly (their protocol did not change) — checked and printed.

Additional outputs (task: negative-free metric candidates + CIs):
  * pAUC-JDR@3(beta) for beta in {0.01, 0.05}: area under the right-continuous
    envelope g(x)=max{JDR: FPR<=x} on [0,beta], /beta.  Bounded [0,1], >=0.
  * JDR@3 at FPR<=beta (best compliant point), beta in {0.01, 0.05}.
  * silence-clipped NDU: family-level clip max(NDU_fam,0) then macro; and
    macro-level clip max(macro,0).  (Family-level clip is the 'operator may
    stay silent per family' convention.)
  * stream-clustered bootstrap (B=1000, seed 0): CI for macro NDU, for the
    PACE-minus-best-comparator margin, and P(PACE rank 1), at lambda slices.

Writes results/r34_unified_by_family.csv, r34_unified_macro.csv (r32 schema),
results/r34_new_metrics_by_family.csv, results/r34_bootstrap.csv, and a full
console report (also compares PACE r32 vs r34 cells).
"""
from __future__ import annotations

import csv
import sys
import time
from collections import defaultdict
from math import floor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R17 = HERE.parent / "codex_round17_score_to_fire_diagnosis"
R18 = HERE.parent / "codex_round18_online_policies"
R20 = HERE.parent / "codex_round20_envelope_ablation"
TIMELINE = R17 / "results" / "timeline"
import os as _os  # noqa: E402
ENV = Path(_os.environ.get("PACE_ENV_DIR",
                           str(R20 / "results" / "env_scores")))
X22 = R20 / "results" / "x22_scores"
OUT = HERE / "results"
for p in (R17, R18, R20, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from analyze_round17_score_to_fire import load_stream  # noqa: E402
from analyze_round18_methods import conformal  # noqa: E402
from route_r204 import route_mask  # noqa: E402
from r26_eval import apply_overrides  # noqa: E402
from r29_edr import (baseline_channels, load_micro_scores, pauc_step,  # noqa: E402
                     FINE, MIN_SEED)

LAMBDAS = tuple(round(float(x), 6) for x in np.linspace(0.0, 2.0, 41))
SLICES = (0.0, 0.2, 0.45, 0.5, 1.0, 2.0)
BETAS = (0.01, 0.05)
B_BOOT = 1000
FAMS = ('SWaT', 'MSDS', 'Eadro', 'GAIA', 'Nonlinear', 'RCAEval', 'DejaVu',
        'PetShop', 'Nezha', 'WADI', 'LEMMA')
METHODS = ("PACE", "TSAD-TranAD", "TSAD-CATCH", "TSAD-TFMAE",
           "Domain-BOCPD", "Domain-MTGFlow", "Domain-D3R")
SPECS = ("main", "pmab")
NA = len(FINE)


def nan_trim(ch, lo, hi):
    """Copy of ch with cal-window [lo:hi) values > med+8*IQR set to NaN ==
    trim_cal for every downstream finite-filtering cal consumer."""
    seg = ch[lo:hi]
    fin = seg[np.isfinite(seg)]
    if len(fin) < MIN_SEED:
        return ch
    med = float(np.median(fin))
    q75, q25 = np.percentile(fin, [75, 25])
    bound = med + 8.0 * max(float(q75 - q25), 1e-9)
    m = np.isfinite(seg) & (seg > bound)
    if not m.any():
        return ch
    out = ch.copy()
    out[lo:hi] = np.where(m, np.nan, seg)
    return out


def jdr_fpr(fire, E, N, hit3):
    fire = np.asarray(fire, bool)
    fpr = float((fire & N).sum()) / max(int(N.sum()), 1)
    jdr = float((fire & E & hit3).sum()) / max(int(E.sum()), 1)
    return jdr, fpr


# --------------------------------------------------- PACE fires, unified trim
def pace_main_fires(sid, a, b, T, confirm, fe, alphas):
    """r29 oldmain_fires logic with unified cal trimming (NaN-injected)."""
    fires = {}
    xp = X22 / f"{sid}__x22_s42.npz"
    ep = ENV / f"{sid}__s42__a3e.npz"
    if xp.exists():
        z = np.load(xp, allow_pickle=True)
        dyn = np.asarray(z["ratio_cell_ME"], np.float64)
        con = np.asarray(z["ratio_cell_L_abs"], np.float64)
        if len(dyn) == T:
            dyn = nan_trim(dyn, a, b)
            con = nan_trim(con, a, b)
            ultra = np.zeros(T, bool)
            for ch in (dyn, con):
                cal = ch[a:b][np.isfinite(ch[a:b])]
                if len(cal) >= MIN_SEED:
                    tu = conformal(cal, 0.001)
                    if np.isfinite(tu):
                        ultra |= np.isfinite(ch) & (ch > tu)
            for alpha in alphas:
                r = route_mask(dyn, con, a, b, alpha)
                if r is None:
                    continue
                fires[alpha] = ((r[0] & confirm) | (r[0] & ultra)) & fe
    elif ep.exists():
        z = np.load(ep, allow_pickle=True)
        if "ratio_a3e" in z.files:
            sc = np.asarray(z["ratio_a3e"], np.float64)
            if len(sc) == T:
                sc = nan_trim(sc, a, b)
                cal = sc[a:b][np.isfinite(sc[a:b])]
                if len(cal) >= MIN_SEED:
                    tu = conformal(cal, 0.001)
                    ultra = np.isfinite(sc) & np.isfinite(tu) & (sc > tu)
                    for alpha in alphas:
                        hit = np.isfinite(sc) & (sc > conformal(cal, alpha)) & fe
                        fires[alpha] = (hit & confirm) | (ultra & fe)
    return fires


def load_a3e_trim(sid, a, b, T):
    ep = ENV / f"{sid}__s42__a3e.npz"
    if ep.exists():
        z = np.load(ep, allow_pickle=True)
        if "ratio_a3e" in z.files:
            sc = np.asarray(z["ratio_a3e"], np.float64)
            if len(sc) == T:
                return nan_trim(sc, a, b)
    return None


# ----------------------------------------------------------------------- run
def run():
    t0 = time.time()
    micro_scores = load_micro_scores()

    # per-stream matrices for bootstrap: pts[(fam,method,spec)] = list of
    # (jdr_row[NA], fpr_row[NA]) with NaN where alpha unavailable
    pts = defaultdict(list)

    n = 0
    for p in sorted(TIMELINE.glob("*.npz")):
        s0 = load_stream(p)
        if s0 is None or s0["meta"]["dataset_family"] == "Lotka":
            continue
        meta = s0["meta"]
        s = apply_overrides(s0)
        sid = meta["stream_id"]
        fam = meta["dataset_family"]
        a, b = int(meta["a"]), int(meta["b"])
        T = len(s0["ratio_score"])
        fe = np.arange(T) >= b
        E = np.asarray(s["E"], bool) & fe
        N = np.asarray(s["N"], bool) & fe
        if E.sum() == 0 or N.sum() == 0:
            continue
        hit3 = np.asarray(s["hit3"], bool)
        confirm = (np.asarray(s0["raw_confirm"], bool)
                   | np.asarray(s0["head_confirm"], bool)
                   | np.asarray(s0["morph_confirm"], bool))

        # PACE main (unified trim)
        fires = pace_main_fires(sid, a, b, T, confirm, fe, FINE)
        if fires:
            jr = np.full(NA, np.nan)
            fr = np.full(NA, np.nan)
            for i, alpha in enumerate(FINE):
                if alpha in fires:
                    jr[i], fr[i] = jdr_fpr(fires[alpha], E, N, hit3)
            pts[(fam, "PACE", "main")].append((jr, fr))

        # PACE pmab (raw a3e stream, trimmed cal, no gate)
        sc = load_a3e_trim(sid, a, b, T)
        if sc is not None:
            cal = sc[a:b][np.isfinite(sc[a:b])]
            if len(cal) >= MIN_SEED:
                jr = np.full(NA, np.nan)
                fr = np.full(NA, np.nan)
                fin = np.isfinite(sc)
                for i, alpha in enumerate(FINE):
                    fire = fin & (sc > conformal(cal, alpha)) & fe
                    jr[i], fr[i] = jdr_fpr(fire, E, N, hit3)
                pts[(fam, "PACE", "pmab")].append((jr, fr))

        # baselines (identical to r32; trimmed seed as always)
        for label, (full, seed) in baseline_channels(
                meta, sid, T, b, micro_scores).items():
            jr = np.full(NA, np.nan)
            fr = np.full(NA, np.nan)
            fin = np.isfinite(full)
            for i, alpha in enumerate(FINE):
                fire = fin & (full > conformal(seed, alpha)) & fe
                jr[i], fr[i] = jdr_fpr(fire, E, N, hit3)
            for spec in SPECS:
                pts[(fam, label, spec)].append((jr, fr))

        n += 1
        if n % 300 == 0:
            print(f"[r34] {n} sids {time.time() - t0:.0f}s", flush=True)

    # -------- family curves (nanmean over streams at each alpha)
    curves = {}
    mats = {}
    for key, lst in pts.items():
        J = np.stack([x[0] for x in lst])
        F = np.stack([x[1] for x in lst])
        mats[key] = (J, F)
        with np.errstate(invalid="ignore"):
            jm = np.nanmean(J, 0)
            fm = np.nanmean(F, 0)
        ok = np.isfinite(jm) & np.isfinite(fm)
        curves[key] = (jm[ok], fm[ok])

    def ndu_of(key, lam):
        c = curves.get(key)
        if c is None or len(c[0]) == 0:
            return None
        return float(np.max(c[0] - lam * c[1]))

    # -------- write NDU by-family + macro (r32 schema)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "r34_unified_by_family.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset_family", "method", "spec", "lambda", "ndu"])
        for spec in SPECS:
            for fam in FAMS:
                for method in METHODS:
                    if (fam, method, spec) not in curves:
                        continue
                    for lam in LAMBDAS:
                        w.writerow([fam, method, spec, lam,
                                    round(ndu_of((fam, method, spec), lam), 6)])

    def macro_at(spec, method, lam):
        vals = [ndu_of((fam, method, spec), lam) for fam in FAMS
                if (fam, method, spec) in curves]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    with open(OUT / "r34_unified_macro.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["spec", "method", "lambda", "ndu_macro", "n_fams"])
        for spec in SPECS:
            for method in METHODS:
                nf = sum((fam, method, spec) in curves for fam in FAMS)
                if nf == 0:
                    continue
                for lam in LAMBDAS:
                    w.writerow([spec, method, lam,
                                round(macro_at(spec, method, lam), 6), nf])

    # -------- console: unified-protocol main table + ranks + crossover
    print("\n== R34 UNIFIED main macro pointwise-NDU@3 ==")
    print("method," + ",".join(f"lam={x}" for x in SLICES))
    for m in METHODS:
        print(m + "," + ",".join(f"{macro_at('main', m, x):.4f}"
                                 for x in SLICES))
    first_lead = None
    stable = None
    for lam in LAMBDAS:
        scored = sorted(((m, macro_at('main', m, lam)) for m in METHODS),
                        key=lambda t: -t[1])
        lead = scored[0][0] == "PACE"
        if lead and first_lead is None:
            first_lead = lam
        stable = lam if (lead and stable is None) else (
            stable if lead else None)
    print(f"crossover: first rank-1 lambda={first_lead}, stable from {stable}")

    # per-family table + win counts at 0.5/1.0/2.0
    for lam in (0.5, 1.0, 2.0):
        wins = {m: 0 for m in METHODS}
        print(f"\n== per-family main NDU@3(lambda={lam}) ==")
        print("family," + ",".join(METHODS))
        for fam in FAMS:
            vals = {m: ndu_of((fam, m, 'main'), lam) for m in METHODS}
            best = max((m for m in METHODS if vals[m] is not None),
                       key=lambda m: vals[m])
            wins[best] += 1
            print(fam + "," + ",".join(
                f"{vals[m]:.3f}" if vals[m] is not None else "-"
                for m in METHODS))
        print("families led: " + ", ".join(f"{m}={wins[m]}" for m in METHODS))

    # -------- PACE r32-vs-r34 comparison (protocol effect on PACE cells)
    print("\n== PACE main macro: r32 (untrimmed PACE cal) vs r34 (unified) ==")
    r32 = {}
    with open(OUT / "r32_ndu_pointwise_macro.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["spec"] == "main":
                r32[(r["method"], float(r["lambda"]))] = float(r["ndu_macro"])
    for lam in SLICES:
        a32 = r32.get(("PACE", lam))
        a34 = macro_at('main', 'PACE', lam)
        print(f"  lam={lam}: r32={a32:.4f} r34={a34:.4f} delta={a34-a32:+.4f}")
    base_delta = max(abs(r32[(m, lam)] - macro_at('main', m, lam))
                     for m in METHODS[1:] for lam in SLICES)
    print(f"  baseline max |r32-r34| (should be 0): {base_delta:.6f}")

    # -------- NEW METRICS: pAUC-JDR, JDR@beta, silence-clipped NDU
    rows = []
    print("\n== NEW METRICS (main spec) ==")
    for beta in BETAS:
        print(f"\n-- pAUC-JDR@3(beta={beta}) and JDR@3@FPR<={beta} --")
        print("method,macro_pauc,macro_jdr_at_beta")
        for m in METHODS:
            pas, jbs = [], []
            for fam in FAMS:
                c = curves.get((fam, m, 'main'))
                if c is None:
                    continue
                pts2 = list(zip(c[1], c[0]))            # (fpr, jdr)
                pa = pauc_step(pts2, beta)
                comp = [j for f, j in pts2 if f <= beta]
                jb = max(comp) if comp else 0.0
                pas.append(pa)
                jbs.append(jb)
                rows.append(dict(dataset_family=fam, method=m, beta=beta,
                                 pauc_jdr=round(pa, 6),
                                 jdr_at_beta=round(jb, 6)))
            print(f"{m},{np.mean(pas):.4f},{np.mean(jbs):.4f}")
    with open(OUT / "r34_new_metrics_by_family.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset_family", "method", "beta",
                                           "pauc_jdr", "jdr_at_beta"])
        w.writeheader()
        w.writerows(rows)

    print("\n-- silence-clipped NDU (family-level clip max(NDU_fam,0)) --")
    print("method," + ",".join(f"lam={x}" for x in SLICES))
    for m in METHODS:
        cells = []
        for lam in SLICES:
            vals = [max(ndu_of((fam, m, 'main'), lam), 0.0) for fam in FAMS
                    if (fam, m, 'main') in curves]
            cells.append(f"{np.mean(vals):.4f}")
        print(m + "," + ",".join(cells))
    print("-- macro-level clip is max(row above from plain table, 0) --")

    # -------- per-family pAUC table (beta=0.05) for the grouped report
    print("\n== per-family pAUC-JDR@3(0.05), main ==")
    print("family," + ",".join(METHODS))
    for fam in FAMS:
        cells = []
        for m in METHODS:
            c = curves.get((fam, m, 'main'))
            if c is None:
                cells.append("-")
            else:
                cells.append(f"{pauc_step(list(zip(c[1], c[0])), 0.05):.4f}")
        print(fam + "," + ",".join(cells))

    # -------- stream-clustered bootstrap
    print("\n== bootstrap (B=1000, stream-resampled within family) ==")
    rng = np.random.default_rng(0)
    slices_b = (0.45, 0.5, 1.0, 2.0)
    # pre-index matrices per (method) -> {fam: (J,F)}
    boot_rows = []
    macros = {m: {lam: np.empty(B_BOOT) for lam in slices_b} for m in METHODS}
    for bi in range(B_BOOT):
        for m in METHODS:
            fam_ndu = {lam: [] for lam in slices_b}
            for fam in FAMS:
                key = (fam, m, 'main')
                if key not in mats:
                    continue
                J, F = mats[key]
                idx = rng.integers(0, len(J), len(J))
                with np.errstate(invalid="ignore"):
                    jm = np.nanmean(J[idx], 0)
                    fm = np.nanmean(F[idx], 0)
                ok = np.isfinite(jm) & np.isfinite(fm)
                if not ok.any():
                    continue
                for lam in slices_b:
                    fam_ndu[lam].append(float(np.max(jm[ok] - lam * fm[ok])))
            for lam in slices_b:
                macros[m][lam][bi] = float(np.mean(fam_ndu[lam]))
    for lam in slices_b:
        pace = macros["PACE"][lam]
        best_other = np.max(np.stack([macros[m][lam] for m in METHODS[1:]]), 0)
        margin = pace - best_other
        lo, hi = np.percentile(margin, [2.5, 97.5])
        p1 = float(np.mean(margin > 0))
        plo, phi = np.percentile(pace, [2.5, 97.5])
        print(f"  lam={lam}: PACE macro CI [{plo:.4f},{phi:.4f}]  "
              f"margin CI [{lo:+.4f},{hi:+.4f}]  P(PACE rank1)={p1:.3f}")
        boot_rows.append(dict(lambda_=lam, pace_lo=round(plo, 6),
                              pace_hi=round(phi, 6), margin_lo=round(lo, 6),
                              margin_hi=round(hi, 6), p_rank1=round(p1, 4)))
    with open(OUT / "r34_bootstrap.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["lambda_", "pace_lo", "pace_hi",
                                           "margin_lo", "margin_hi",
                                           "p_rank1"])
        w.writeheader()
        w.writerows(boot_rows)

    print(f"\n[R34-DONE] sids={n} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    run()
