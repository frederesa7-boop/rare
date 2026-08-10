# -*- coding: utf-8 -*-
"""R46: PACE-internal validation-locked deployment ablation (the reviewer's
missing table, and the no-test-label evidence for the mainline choice).

Variants (fire rule at level alpha; all use unified trimming, fit=[a:m),
val=[m:b), the capped selection rule, and the beta=0.05 alert-rate regulator
exactly as the declared deployment tiers):

  lite      single a3e channel, fire = b_t (plain conformal crossing)
  +router   dual x22 channels + three-mode router where fitted, fire = b_t
  +confirm  routed candidate AND confirm disjunction
  +ultra    routed candidate, extreme-tail bypass included (no confirm)
  full      production final action (conj on continuous / disj on case)

Every variant deploys per stream on the curated panel (families where a
validation-feasible point exists), beta=0.05, tiers static/cap/reg.
Console: per-variant matched-family macro (fpr, violation, episodes, diag,
TTD) per tier + per-family detail at the regulated tier.
Writes results/r46_internal_deploy.csv.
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
OUT = HERE / "results"
for p in (R17, R18, R20, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from analyze_round17_score_to_fire import load_stream  # noqa: E402
from analyze_round18_methods import conformal  # noqa: E402
from r26_eval import apply_overrides  # noqa: E402
from r29_edr import MIN_SEED  # noqa: E402
from r30_deploy import load_pace  # noqa: E402
from r34_unified_full import nan_trim  # noqa: E402
from r35_rq4_full import rq4_stats  # noqa: E402
from r37_online_reanchor import route_select  # noqa: E402
from r40_multibeta import alpha_for, regulated_fire  # noqa: E402
from confirmation_relock import relock_confirmation  # noqa: E402

BETA = 0.05
VAL_FRAC = 0.67
VAL_MIN = 80
FINE = tuple(round(float(x), 10) for x in np.geomspace(0.002, 0.30, 24))
FAMS = ('SWaT', 'Eadro', 'GAIA', 'RCAEval', 'DejaVu', 'PetShop', 'Nezha',
        'WADI', 'LEMMA')
VARIANTS = ("lite", "lite+confirm", "+router", "+confirm", "+ultra", "full")
TIERS = ("static", "cap", "reg")


def load_a3e_raw(sid, T):
    f = ENV / f"{sid}__s42__a3e.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        if "ratio_a3e" in z.files:
            sc = np.asarray(z["ratio_a3e"], np.float64)
            if len(sc) == T:
                return sc
    return None


def variant_setup(variant, sid, a, m, T, confirm):
    """-> (chans [(tau_base_fn cal, sc)...], sel, conf_eff, ultra_eff, action)
    with cal from trimmed fit [a:m); returns None if infeasible."""
    pace = load_pace(sid, T)
    a3e0 = load_a3e_raw(sid, T)
    dual = pace is not None and pace[0] == "cont"
    ones = np.ones(T, bool)
    zeros = np.zeros(T, bool)
    if variant in ("lite", "lite+confirm") or not dual:
        if a3e0 is None:
            return None
        sc = nan_trim(a3e0, a, m)
        cal = sc[a:m][np.isfinite(sc[a:m])]
        if len(cal) < MIN_SEED:
            return None
        chans = [(cal, sc)]
        sel = np.zeros(T, np.int64)
        tu = conformal(cal, 0.001)
        ultra = np.isfinite(sc) & np.isfinite(tu) & (sc > tu)
        if variant == "lite":
            return chans, sel, ones, zeros, 'disj'      # fire = b only
        if variant == "lite+confirm":
            return chans, sel, confirm, zeros, 'disj'   # b & q, single chan
        if variant == "+router":
            return chans, sel, ones, zeros, 'disj'
        if variant == "+confirm":
            return chans, sel, confirm, zeros, 'disj'   # b & q
        if variant == "+ultra":
            return chans, sel, ones, ultra, 'disj'      # b | u
        return chans, sel, confirm, ultra, 'disj'       # full case rule
    # dual-channel continuous stream, non-lite variants
    _k, ch1, ch2 = pace
    ch1 = nan_trim(ch1, a, m)
    ch2 = nan_trim(ch2, a, m)
    cal_d = ch1[a:m][np.isfinite(ch1[a:m])]
    cal_c = ch2[a:m][np.isfinite(ch2[a:m])]
    if len(cal_d) < MIN_SEED or len(cal_c) < MIN_SEED:
        return None
    chans = [(cal_d, ch1), (cal_c, ch2)]
    sel = route_select(ch1, ch2, cal_c, a, T)   # router active from fit end
    ultra = np.zeros(T, bool)
    for ch, cal in ((ch1, cal_d), (ch2, cal_c)):
        tu = conformal(cal, 0.001)
        if np.isfinite(tu):
            ultra |= np.isfinite(ch) & (ch > tu)
    if variant == "+router":
        return chans, sel, ones, zeros, 'conj'          # b only (q|u == True)
    if variant == "+confirm":
        return chans, sel, confirm, zeros, 'conj'       # b & q
    if variant == "+ultra":
        return chans, sel, zeros, ultra, 'conj'         # b & u
    return chans, sel, confirm, ultra, 'conj'           # full cont rule


def val_curve(chans, sel, conf_eff, ultra_eff, action, m, b, T):
    """fpr_val(alpha) using static thresholds on the val segment [m:b)."""
    val_idx = (np.arange(T) >= m) & (np.arange(T) < b)
    den = int(val_idx.sum())
    if den < VAL_MIN:
        return None
    out = {}
    for alpha in FINE:
        taus = [conformal(cal, alpha) for cal, _ in chans]
        fire = np.zeros(T, bool)
        for ci in range(len(chans)):
            scm = chans[ci][1]
            mci = (sel == ci) & val_idx & np.isfinite(scm) & (scm > taus[ci])
            fire |= mci
        if action == 'conj':
            fire = fire & (conf_eff | ultra_eff)
        else:
            fire = (fire & conf_eff) | ultra_eff
        out[alpha] = float((fire & val_idx).sum()) / den
    return out


def run():
    t0 = time.time()
    acc = defaultdict(lambda: dict(fpr=[], viol=[], epk=[], ttds=[],
                                   n_ev=0, n_diag=0))
    n = 0
    for p in sorted(TIMELINE.glob("*.npz")):
        s0 = load_stream(p)
        if s0 is None or s0["meta"]["dataset_family"] not in FAMS:
            continue
        meta = s0["meta"]
        s = apply_overrides(s0)
        sid = meta["stream_id"]
        fam = meta["dataset_family"]
        a, b = int(meta["a"]), int(meta["b"])
        T = len(s0["ratio_score"])
        m = a + int(floor(VAL_FRAC * (b - a)))
        fe = np.arange(T) >= b
        E = np.asarray(s["E"], bool)
        N = np.asarray(s["N"], bool)
        if (E & fe).sum() == 0 or (N & fe).sum() == 0:
            continue
        hit3 = np.asarray(s["hit3"], bool)
        # Rebuild archived confirmation flags on fit-calibration only.  The
        # suffix [m:b) remains untouched for validation-locked alpha selection.
        confirm = relock_confirmation(s0, a, m)["confirm"]

        for variant in VARIANTS:
            vs = variant_setup(variant, sid, a, m, T, confirm)
            if vs is None:
                continue
            chans, sel, conf_eff, ultra_eff, action = vs
            fprv = val_curve(chans, sel, conf_eff, ultra_eff, action,
                             m, b, T)
            if fprv is None:
                continue
            for tier in TIERS:
                al = alpha_for(fprv, BETA, tier)
                tchans = [(conformal(cal, al), sc) for cal, sc in chans]
                fire = regulated_fire(tchans, sel, conf_eff, ultra_eff,
                                      b, T, action, BETA, tier == "reg")
                fpr, epk, ttds, n_ev = rq4_stats(fire, E, N, hit3, b, T)
                d = acc[(variant, tier, fam)]
                d["fpr"].append(fpr)
                d["viol"].append(float(fpr > BETA))
                d["epk"].append(epk)
                d["ttds"] += ttds
                d["n_ev"] += n_ev
                d["n_diag"] += len(ttds)
        n += 1
        if n % 200 == 0:
            print(f"[r46] {n} {time.time() - t0:.0f}s", flush=True)

    rows = []
    for (variant, tier, fam), d in sorted(acc.items(), key=lambda t: str(t[0])):
        if not d["fpr"]:
            continue
        rows.append(dict(
            variant=variant, tier=tier, dataset_family=fam,
            n=len(d["fpr"]),
            mean_fpr=round(float(np.mean(d["fpr"])), 6),
            violation_rate=round(float(np.mean(d["viol"])), 6),
            episodes_per_1k=round(float(np.mean(d["epk"])), 6),
            ttd_median=(round(float(np.median(d["ttds"])), 1)
                        if d["ttds"] else ""),
            diagnosed_frac=(round(d["n_diag"] / d["n_ev"], 6)
                            if d["n_ev"] else "")))
    with open(OUT / "r46_internal_deploy.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # matched families = those where EVERY variant has deployable streams
    fams_ok = [f for f in FAMS
               if all(acc[(v, "reg", f)]["fpr"] for v in VARIANTS)]
    print(f"\nmatched families ({len(fams_ok)}): {fams_ok}")
    for tier in TIERS:
        print(f"\n== tier={tier} (matched macro) ==")
        print("variant,fpr,viol,epk,diag,ttd")
        for v in VARIANTS:
            ds = [acc[(v, tier, f)] for f in fams_ok]
            fpr = np.mean([np.mean(d["fpr"]) for d in ds])
            vio = np.mean([np.mean(d["viol"]) for d in ds])
            epk = np.mean([np.mean(d["epk"]) for d in ds])
            dia = np.mean([d["n_diag"] / max(d["n_ev"], 1) for d in ds])
            tt = [np.median(d["ttds"]) for d in ds if d["ttds"]]
            print(f"{v},{fpr:.4f},{vio:.2f},{epk:.1f},{dia:.3f},"
                  f"{np.median(tt) if tt else float('nan'):.1f}")
    print("\n== regulated tier, per-family diag (variant rows) ==")
    print("variant," + ",".join(fams_ok))
    for v in VARIANTS:
        cells = []
        for f in fams_ok:
            d = acc[(v, "reg", f)]
            cells.append(f"{d['n_diag'] / max(d['n_ev'], 1):.3f}")
        print(v + "," + ",".join(cells))
    print(f"\n[R46-DONE] sids={n} {time.time() - t0:.0f}s")


if __name__ == "__main__":
    run()
