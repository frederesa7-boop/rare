# -*- coding: utf-8 -*-
"""R30 DEPLOYMENT experiment: test-time-frozen operating point (alpha* selected
BEFORE any test point is seen) vs the two reference protocols.

Reviewer distinction being answered: a *deployment* experiment must lock its
parameters on data available before test; a *parameter sweep* selects alpha
post-hoc on the test grid.  For every stream and every method we report THREE
protocols, all under the SAME fire logic and v2 labels:

  deploy  (the real deployment): the calibration segment [a:b] is SPLIT into
          fit=[a:m] and val=[m:b], m = a + floor(0.67*(b-a)).  Using only the
          fact that val is all-normal, we reverse-solve alpha* on val with a
          24-point fine grid geomspace(0.002,0.30,24): tau from the FIT segment,
          run the COMPLETE fire logic on val, FPR_val = |fired&val|/|val|.
          alpha* = LARGEST grid alpha with FPR_val <= beta (0.05); if even the
          smallest grid alpha over-fires, alpha* = 0.002 and the stream is
          flagged val_fail.  alpha* is then FROZEN and applied to the test
          region t>=b.  Threshold-calibration convention: OPTION B --- the
          final test threshold is re-estimated on the FIT segment [a:m] only
          (NOT the full [a:b]).  Rationale: the exact threshold validated on
          val is the one shipped to test, so FPR_val is an honest held-out
          predictor of test FPR (self-check confirms test_fpr ~ FPR_val).
          Streams whose val holds < 80 finite points cannot support a holdout
          and are flagged val_short -> excluded from the deploy column (naive
          and oracle are still reported).

  naive   alpha = beta = 0.05 fixed, threshold on the FULL [a:b] calibration.

  oracle  post-hoc: over the coarse grid ALPHAS=(.01,.03,.05,.10), threshold on
          FULL [a:b], pick the max test jdl@3 among alphas with test FPR<=0.05
          (== current View B, the parameter-sweep upper bound).

Methods (7): PACE = Ours-old-mainline (router x22 dyn/con + F1 confirm + ultra
for continuous / a3e conformal + confirm + ultra for micro), and 6 baselines
TSAD-TranAD/CATCH/TFMAE + Domain-BOCPD/MTGFlow/D3R (conformal on a trimmed
calibration pool).  Baselines calibrate from a normal *pool* (score_cal) rather
than a timeline slice, so their fit/val split is a 67/33 split of that pool
(the natural analog; the >=80 val gate therefore never bites for baselines --
this asymmetry is inherent and reported).

Test metrics: jdl_f1@3, fpr_N (both restricted to the test region t>=b), and
first-m=3 single-point EDR@3 (event = maximal contiguous E-run in t>=b).
Family aggregate = per-stream mean first.  Lotka skipped -> 11 families.

Writes results/r30_deploy_by_family.csv.  Run with --selfcheck to print, for
one SWaT and one MSDS stream, alpha* / FPR_val / test_fpr before the full run.
"""
from __future__ import annotations

import argparse
import csv
import json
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
from analyze_round18_methods import ALPHAS, conformal  # noqa: E402
from route_r204 import route_mask  # noqa: E402
import r26_eval as E26  # noqa: E402
from r26_eval import apply_overrides, trim_cal  # noqa: E402
from r29_edr import event_ids, firstm_frame, diag_count  # noqa: E402  (reuse EDR)

MIN_SEED = 8
BETA = 0.05
NAIVE_ALPHA = 0.05
VAL_FRAC = 0.67
VAL_MIN = 80                     # >=80 finite val points required to deploy
FINE = tuple(round(float(x), 10) for x in np.geomspace(0.002, 0.30, 24))
FAMS = ('SWaT', 'MSDS', 'Eadro', 'GAIA', 'Nonlinear', 'WADI', 'LEMMA',
        'RCAEval', 'DejaVu', 'PetShop', 'Nezha')
METHODS = ("PACE", "TSAD-TranAD", "TSAD-CATCH", "TSAD-TFMAE",
           "Domain-BOCPD", "Domain-MTGFlow", "Domain-D3R")


# ---------------------------------------------------------------- test metrics
def test_scores(fire, E, N, hit3, b, T, want_edr):
    """(jdl_f1@3, fpr_N, edr3) with E/N/fire restricted to the test region."""
    fe = np.arange(T) >= b
    fire = np.asarray(fire, bool) & fe
    Ef = np.asarray(E, bool) & fe
    Nf = np.asarray(N, bool) & fe
    h3 = np.asarray(hit3, bool)
    fmask = fire & Ef
    tp = int((fmask & h3).sum())
    miss = int((fmask & ~h3).sum())
    fp = int((fire & Nf).sum()) + miss
    fn = int((Ef & ~fire).sum()) + miss
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = int((fire & Nf).sum()) / max(int(Nf.sum()), 1)
    edr = np.nan
    if want_edr:
        eid, n_ev = event_ids(Ef)
        if n_ev > 0:
            frame = firstm_frame(fire, Ef, eid)
            edr = diag_count(frame, h3) / n_ev
    return f1, fpr, edr


# ------------------------------------------------------------ PACE fire logic
def pace_cont_fire(dyn, con, confirm, lo, hi, alpha):
    """Router(dyn/con on cal=[lo:hi]) + F1 confirm + ultra(0.001).  Fires t>=hi."""
    r = route_mask(dyn, con, lo, hi, alpha)
    if r is None:
        return None
    fired = r[0]
    ultra = np.zeros(len(dyn), bool)
    for ch in (dyn, con):
        cal = ch[lo:hi][np.isfinite(ch[lo:hi])]
        if len(cal) >= MIN_SEED:
            tu = conformal(cal, 0.001)
            if np.isfinite(tu):
                ultra |= np.isfinite(ch) & (ch > tu)
    return (fired & confirm) | (fired & ultra)


def pace_micro_fire(sc, confirm, lo, hi, alpha, fire_from):
    """a3e conformal(cal=[lo:hi]) + F1 confirm + ultra(0.001).  Fires t>=fire_from."""
    cal = sc[lo:hi][np.isfinite(sc[lo:hi])]
    if len(cal) < MIN_SEED:
        return None
    tau = conformal(cal, alpha)
    tu = conformal(cal, 0.001)
    reg = np.arange(len(sc)) >= fire_from
    fin = np.isfinite(sc)
    hit = fin & (sc > tau) & reg
    ultra = fin & np.isfinite(tu) & (sc > tu) & reg
    return (hit & confirm) | ultra


def load_pace(sid, T):
    """Return ('cont', dyn, con) | ('micro', sc) | None for a stream."""
    xp = X22 / f"{sid}__x22_s42.npz"
    ep = ENV / f"{sid}__s42__a3e.npz"
    if xp.exists():
        z = np.load(xp, allow_pickle=True)
        dyn = np.asarray(z["ratio_cell_ME"], np.float64)
        con = np.asarray(z["ratio_cell_L_abs"], np.float64)
        if len(dyn) == T and len(con) == T:
            return ("cont", dyn, con)
    if ep.exists():
        z = np.load(ep, allow_pickle=True)
        if "ratio_a3e" in z.files:
            sc = np.asarray(z["ratio_a3e"], np.float64)
            if len(sc) == T:
                return ("micro", sc, None)
    return None


def pace_deploy(kind, ch1, ch2, confirm, a, m, b, T):
    """Select alpha* on val=[m:b] (fit=[a:m]) then freeze on test (fit=[a:m]).
    Returns (alpha_star, val_fail, fpr_val, test_fire) or None if val_short."""
    val_idx = (np.arange(T) >= m) & (np.arange(T) < b)
    prim = ch1 if kind == "cont" else ch1
    fin_prim = np.isfinite(prim)
    den = int((val_idx & fin_prim).sum())
    if den < VAL_MIN:
        return None                                  # val_short
    best_alpha, best_fpr = None, None
    for alpha in FINE:
        if kind == "cont":
            fv = pace_cont_fire(ch1, ch2, confirm, a, m, alpha)
        else:
            fv = pace_micro_fire(ch1, confirm, a, m, alpha, m)
        if fv is None:
            continue
        fpr_val = int((fv & val_idx).sum()) / den
        if fpr_val <= BETA:
            best_alpha, best_fpr = alpha, fpr_val    # ascending grid -> keep max
    val_fail = best_alpha is None
    alpha_star = FINE[0] if val_fail else best_alpha
    if kind == "cont":
        tf = pace_cont_fire(ch1, ch2, confirm, a, m, alpha_star)
        # recompute FPR_val for the frozen alpha* (val_fail case)
        fv = tf
    else:
        fv = pace_micro_fire(ch1, confirm, a, m, alpha_star, m)
        tf = pace_micro_fire(ch1, confirm, a, m, alpha_star, b)
    if tf is None:
        return None
    fpr_val = int((fv & val_idx).sum()) / den if val_fail else best_fpr
    return alpha_star, val_fail, fpr_val, tf


def pace_grid_full(kind, ch1, ch2, confirm, a, b, T, alphas):
    """Fire masks with FULL-[a:b] calibration for naive/oracle (fires t>=b)."""
    out = {}
    for alpha in alphas:
        if kind == "cont":
            f = pace_cont_fire(ch1, ch2, confirm, a, b, alpha)
        else:
            f = pace_micro_fire(ch1, confirm, a, b, alpha, b)
        if f is not None:
            out[alpha] = f
    return out


# ------------------------------------------------------------ baseline pools
def load_micro_pools():
    """sid -> {label: (score_seg, pool_key)}, and pools[pool_key] = raw score_cal."""
    micro = {}
    pools = {}
    for path in sorted(E26.MICROCAL.glob("micro__*__cal.npz")):
        method = path.stem.split("__")[-2]
        if method not in E26.TSAD + E26.DOM:
            continue
        with np.load(path, allow_pickle=True) as data:
            payload = {k: data[k] for k in data.files}
        pool_key = path.stem
        pools[pool_key] = np.asarray(payload["score_cal"], np.float64)
        smap = json.loads(str(payload["stream_map_json"]))
        score = np.asarray(payload["score_te"], np.float64)
        keys = np.asarray(payload["case_keys"], dtype=object)
        offs = np.asarray(payload["case_offsets"], np.int64)
        lens = np.asarray(payload["case_lengths"], np.int64)
        label = f"TSAD-{method}" if method in E26.TSAD else (
            "Domain-BOCPD" if method == "BARO-BOCPD" else f"Domain-{method}")
        for ck, off, ln in zip(keys, offs, lens):
            for sid in smap.get(str(ck), []):
                micro.setdefault(sid, {})[label] = (
                    score[int(off):int(off + ln)], pool_key)
    return micro, pools


_bl_alpha = {}                                        # pool_key -> (alpha*,fail,fit_seed)


def baseline_deploy(pool_key, raw_pool):
    """67/33 split of the normal pool; alpha* = max fine grid alpha with
    FPR_val = mean(val > conformal(trim(fit), alpha)) <= beta.  Memoized."""
    if pool_key in _bl_alpha:
        return _bl_alpha[pool_key]
    pool = np.asarray(raw_pool, np.float64)
    pool = pool[np.isfinite(pool)]
    m2 = int(floor(VAL_FRAC * len(pool)))
    fit_seed = trim_cal(pool[:m2])
    val = pool[m2:]
    if len(val) < VAL_MIN or len(fit_seed) < MIN_SEED:
        res = None
    else:
        best_alpha, best_fpr = None, None
        for alpha in FINE:
            tau = conformal(fit_seed, alpha)
            fpr = float(np.mean(val > tau))
            if fpr <= BETA:
                best_alpha, best_fpr = alpha, fpr
        fail = best_alpha is None
        alpha_star = FINE[0] if fail else best_alpha
        fpr_val = float(np.mean(val > conformal(fit_seed, alpha_star))) if fail else best_fpr
        res = (alpha_star, fail, fit_seed, fpr_val)
    _bl_alpha[pool_key] = res
    return res


# ------------------------------------------------------------------- driver
def build_baseline_channels(meta, sid, T, b, micro, pools):
    """label -> (full_score[NaN warmup], full_trim_seed, pool_key, raw_pool)."""
    chans = {}
    if meta.get("panel") == "continuous":
        ds = str(meta.get("dataset_name", "")).lower()
        for method in E26.TSAD + E26.DOM:
            f9 = E26.R9CAL / f"{ds}__{method}__cal.npz"
            if not f9.exists():
                continue
            z9 = np.load(f9, allow_pickle=True)
            ste = np.asarray(z9["score_te"], np.float64)
            if len(ste) != T - b:
                continue
            raw = np.asarray(z9["score_cal"], np.float64)
            seed = trim_cal(raw)
            if len(seed) < MIN_SEED:
                continue
            full = np.full(T, np.nan)
            full[b:] = ste
            label = f"TSAD-{method}" if method in E26.TSAD else (
                "Domain-BOCPD" if method == "BARO-BOCPD" else f"Domain-{method}")
            chans[label] = (full, seed, f"cont__{ds}__{method}", raw)
    elif sid in micro:
        for label, (score, pool_key) in micro[sid].items():
            if len(score) != T - b:
                continue
            raw = pools[pool_key]
            seed = trim_cal(raw)
            if len(seed) < MIN_SEED:
                continue
            full = np.full(T, np.nan)
            full[b:] = score
            chans[label] = (full, seed, pool_key, raw)
    return chans


def oracle_from_grid(per_alpha):
    """per_alpha: {alpha: (f1,fpr)} over ALPHAS. -> (oracle_f1, oracle_fpr)."""
    comp = [(f1, fpr) for f1, fpr in per_alpha.values() if fpr <= BETA]
    if comp:
        f1 = max(f for f, _ in comp)
        fpr = min(fp for f, fp in comp if f == f1)
        return f1, fpr
    # none compliant: report the best-effort lowest-FPR point
    fpr = min(fp for _, fp in per_alpha.values())
    return 0.0, fpr


def run(selfcheck=False):
    t0 = time.time()
    micro, pools = load_micro_pools()

    # accumulators keyed by (fam, method)
    present = defaultdict(set)
    naive_l = defaultdict(list)      # (f1,fpr)
    oracle_l = defaultdict(list)     # (f1,fpr)
    deploy_l = defaultdict(list)     # (f1,fpr,edr)
    alpha_l = defaultdict(list)      # alpha*
    valshort = defaultdict(int)
    valfail = defaultdict(int)

    sc_swat = sc_msds = None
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
        m = a + int(floor(VAL_FRAC * (b - a)))
        E = np.asarray(s["E"], bool)
        N = np.asarray(s["N"], bool)
        fe = np.arange(T) >= b
        if (E & fe).sum() == 0 or (N & fe).sum() == 0:
            continue
        hit3 = np.asarray(s["hit3"], bool)
        confirm = (np.asarray(s0["raw_confirm"], bool)
                   | np.asarray(s0["head_confirm"], bool)
                   | np.asarray(s0["morph_confirm"], bool))

        # ---------------- PACE ----------------
        pace = load_pace(sid, T)
        if pace is not None:
            kind, ch1, ch2 = pace
            grid = pace_grid_full(kind, ch1, ch2, confirm, a, b, T, ALPHAS)
            if grid:
                present[(fam, "PACE")].add(sid)
                per_alpha = {al: test_scores(f, E, N, hit3, b, T, False)[:2]
                             for al, f in grid.items()}
                if NAIVE_ALPHA in per_alpha:
                    naive_l[(fam, "PACE")].append(per_alpha[NAIVE_ALPHA])
                oracle_l[(fam, "PACE")].append(oracle_from_grid(per_alpha))
                dep = pace_deploy(kind, ch1, ch2, confirm, a, m, b, T)
                if dep is None:
                    valshort[(fam, "PACE")] += 1
                else:
                    alpha_star, vfail, fpr_val, tfire = dep
                    f1, fpr, edr = test_scores(tfire, E, N, hit3, b, T, True)
                    deploy_l[(fam, "PACE")].append((f1, fpr, edr))
                    alpha_l[(fam, "PACE")].append(alpha_star)
                    valfail[(fam, "PACE")] += int(vfail)
                    if selfcheck:
                        if fam == "SWaT" and sc_swat is None:
                            sc_swat = (sid, alpha_star, fpr_val, fpr, vfail)
                        if fam == "MSDS" and sc_msds is None:
                            sc_msds = (sid, alpha_star, fpr_val, fpr, vfail)

        # ---------------- baselines ----------------
        chans = build_baseline_channels(meta, sid, T, b, micro, pools)
        for label, (full, seed, pool_key, raw) in chans.items():
            present[(fam, label)].add(sid)
            per_alpha = {}
            for alpha in ALPHAS:
                fire = np.isfinite(full) & (full > conformal(seed, alpha)) & fe
                per_alpha[alpha] = test_scores(fire, E, N, hit3, b, T, False)[:2]
            if NAIVE_ALPHA in per_alpha:
                naive_l[(fam, label)].append(per_alpha[NAIVE_ALPHA])
            oracle_l[(fam, label)].append(oracle_from_grid(per_alpha))
            bd = baseline_deploy(pool_key, raw)
            if bd is None:
                valshort[(fam, label)] += 1
                continue
            alpha_star, vfail, fit_seed, _fv = bd
            tau = conformal(fit_seed, alpha_star)
            fire = np.isfinite(full) & (full > tau) & fe
            f1, fpr, edr = test_scores(fire, E, N, hit3, b, T, True)
            deploy_l[(fam, label)].append((f1, fpr, edr))
            alpha_l[(fam, label)].append(alpha_star)
            valfail[(fam, label)] += int(vfail)

        n += 1
        if selfcheck and sc_swat is not None and sc_msds is not None:
            break
        if not selfcheck and n % 300 == 0:
            print(f"[r30] {n} sids {time.time()-t0:.0f}s", flush=True)

    if selfcheck:
        print("== SELF-CHECK: val-reverse-solved alpha* frozen onto test ==")
        for tag, rec in (("SWaT", sc_swat), ("MSDS", sc_msds)):
            if rec is None:
                print(f"  {tag}: no deployable stream found")
                continue
            sid, al, fprv, fprt, vf = rec
            print(f"  {tag} sid={sid}")
            print(f"    alpha* (from val)   = {al:.6g}   val_fail={bool(vf)}")
            print(f"    FPR_val @alpha*     = {fprv:.4f}   (target <= beta={BETA})")
            print(f"    test_fpr @alpha*    = {fprt:.4f}   (should be ~ FPR_val/beta)")
        print("  -> confirm: alpha* chosen on [m:b] normal, applied unchanged to t>=b")
        return

    # ---------------- aggregate + write ----------------
    rows = []
    for fam in FAMS:
        for method in METHODS:
            key = (fam, method)
            if key not in present:
                continue
            nd = deploy_l[key]
            dj = float(np.mean([x[0] for x in nd])) if nd else float("nan")
            df = float(np.mean([x[1] for x in nd])) if nd else float("nan")
            de = float(np.nanmean([x[2] for x in nd])) if nd else float("nan")
            nv = naive_l[key]
            nj = float(np.mean([x[0] for x in nv])) if nv else float("nan")
            nf = float(np.mean([x[1] for x in nv])) if nv else float("nan")
            ov = oracle_l[key]
            oj = float(np.mean([x[0] for x in ov])) if ov else float("nan")
            of = float(np.mean([x[1] for x in ov])) if ov else float("nan")
            am = float(np.median(alpha_l[key])) if alpha_l[key] else float("nan")
            rows.append(dict(
                dataset_family=fam, method=method,
                deploy_jdl3=round(dj, 6), deploy_fpr=round(df, 6),
                deploy_edr3=round(de, 6), naive_jdl3=round(nj, 6),
                naive_fpr=round(nf, 6), oracle_jdl3=round(oj, 6),
                oracle_fpr=round(of, 6), n_streams=len(present[key]),
                n_val_ok=len(nd), alpha_star_median=round(am, 6),
                n_val_short=valshort[key], n_val_fail=valfail[key]))

    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["dataset_family", "method", "deploy_jdl3", "deploy_fpr",
              "deploy_edr3", "naive_jdl3", "naive_fpr", "oracle_jdl3",
              "oracle_fpr", "n_streams", "n_val_ok", "alpha_star_median",
              "n_val_short", "n_val_fail"]
    with open(OUT / "r30_deploy_by_family.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"[R30-DONE] sids={n} rows={len(rows)} {time.time()-t0:.0f}s "
          f"-> {OUT/'r30_deploy_by_family.csv'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    run(selfcheck=args.selfcheck)
