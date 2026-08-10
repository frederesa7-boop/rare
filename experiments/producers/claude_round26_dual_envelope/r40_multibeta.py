# -*- coding: utf-8 -*-
"""R40: deployment on the curated panel across FOUR alert budgets
beta in {0.01, 0.025, 0.05, 0.10}, at the three declared tiers
(static / +cap / +cap+regulated), for the 5 audited gates.

Per-stream optimisation: the validation FPR curve fpr_val(alpha) over the FINE
grid is computed ONCE per stream (the expensive sweep) and reused to derive
alpha* for every (beta, tier); each (beta, tier) then costs one test replay.

Tier rules per beta:
  static  alpha* = largest alpha with fpr_val <= beta (r30 rule)
  cap     alpha* = largest alpha with fpr_val <= beta AND alpha <= beta
  reg     cap alpha* + alert-rate regulator with target beta
Violation = 1[test FPR > beta].

Writes results/r40_multibeta_by_family.csv + console macro summary
(PACE + matched-family comparator ranges per beta/tier).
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
OUT = HERE / "results"
for p in (R17, R18, R20, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from analyze_round17_score_to_fire import load_stream  # noqa: E402
from analyze_round18_methods import conformal  # noqa: E402
from r26_eval import apply_overrides  # noqa: E402
from r29_edr import MIN_SEED  # noqa: E402
from r30_deploy import (load_pace, load_micro_pools,  # noqa: E402
                        build_baseline_channels, pace_cont_fire,
                        pace_micro_fire)
from r34_unified_full import nan_trim  # noqa: E402
from r35_rq4_full import rq4_stats  # noqa: E402
from r37_online_reanchor import route_select  # noqa: E402

BETAS = (0.01, 0.025, 0.05, 0.10)
TIERS = ("static", "cap", "reg")
VAL_FRAC = 0.67
VAL_MIN = 80
FINE = tuple(round(float(x), 10) for x in np.geomspace(0.002, 0.30, 24))
FAMS = ('SWaT', 'Eadro', 'GAIA', 'RCAEval', 'DejaVu', 'PetShop', 'Nezha',
        'WADI', 'LEMMA')
METHODS = ("PACE", "TSAD-TranAD", "Domain-BOCPD", "Domain-MTGFlow",
           "Domain-D3R")
SHORT = {"PACE": "PACE", "TSAD-TranAD": "TranAD", "Domain-BOCPD": "BOCPD",
         "Domain-MTGFlow": "MTGFlow", "Domain-D3R": "D3R"}
REG_W = 500
UPDATE_EVERY = 50
DECAY = 0.9


def alpha_for(fprv, beta, tier):
    """alpha* from a val-FPR curve dict {alpha: fpr or None}."""
    compliant = [al for al in FINE
                 if fprv.get(al) is not None and fprv[al] <= beta]
    if tier == "static":
        return max(compliant) if compliant else FINE[0]
    below = [al for al in compliant if al <= beta]
    if below:
        return max(below)
    return max(compliant) if compliant else FINE[0]


def regulated_fire(chans, route_sel, confirm, ultra, b, T, action, beta,
                   regulate):
    taus = [tb for tb, _ in chans]
    bases = [tb for tb, _ in chans]
    fire = np.zeros(T, bool)
    fire_ring = np.zeros(REG_W, np.float64)
    val_ring = np.full(REG_W, np.nan, np.float64)
    ch_ring = np.full(REG_W, -1, np.int64)
    ult_ring = np.zeros(REG_W, np.float64)
    fsum = 0.0
    spos = 0
    for t in range(b, T):
        ci = int(route_sel[t])
        v = chans[ci][1][t]
        crossed = bool(np.isfinite(v) and v > taus[ci])
        if action == 'conj':
            f = crossed and (confirm[t] or ultra[t])
        else:
            f = (crossed and confirm[t]) or bool(ultra[t])
        fire[t] = f
        if not regulate:
            continue
        fsum += float(f) - fire_ring[spos]
        fire_ring[spos] = float(f)
        ult_ring[spos] = float(ultra[t])
        if np.isfinite(v):
            val_ring[spos] = v
            ch_ring[spos] = ci
        spos = (spos + 1) % REG_W
        if (t - b) >= REG_W and (t - b) % UPDATE_EVERY == 0:
            if fsum / REG_W > beta:
                if not ult_ring.any():
                    sel = (ch_ring == ci) & np.isfinite(val_ring)
                    wv = val_ring[sel]
                    if len(wv) >= 20:
                        taus[ci] = max(bases[ci],
                                       float(np.quantile(wv, 1.0 - beta)))
            else:
                for j in range(len(taus)):
                    taus[j] = bases[j] + DECAY * (taus[j] - bases[j])
    return fire


def run():
    t0 = time.time()
    micro_pools, pools = load_micro_pools()
    acc = defaultdict(lambda: dict(fpr=[], viol=[], epk=[], ttds=[],
                                   n_ev=0, n_diag=0))
    # baseline pool alpha curves memoized per pool_key
    pool_curves = {}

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
        confirm = (np.asarray(s0["raw_confirm"], bool)
                   | np.asarray(s0["head_confirm"], bool)
                   | np.asarray(s0["morph_confirm"], bool))

        # ---------------- PACE
        pace = load_pace(sid, T)
        if pace is not None:
            kind, ch1, ch2 = pace
            ch1t = nan_trim(ch1, a, m)
            ch2t = nan_trim(ch2, a, m) if ch2 is not None else None
            val_idx = (np.arange(T) >= m) & (np.arange(T) < b)
            den = int((val_idx & np.isfinite(ch1t)).sum())
            if den >= VAL_MIN:
                fprv = {}
                for alpha in FINE:
                    if kind == "cont":
                        fv = pace_cont_fire(ch1t, ch2t, confirm, a, m, alpha)
                    else:
                        fv = pace_micro_fire(ch1t, confirm, a, m, alpha, m)
                    fprv[alpha] = (None if fv is None else
                                   int((fv & val_idx).sum()) / den)
                # channel setup once
                if kind == "cont":
                    cal_d = ch1t[a:m][np.isfinite(ch1t[a:m])]
                    cal_c = ch2t[a:m][np.isfinite(ch2t[a:m])]
                    ok = len(cal_d) >= MIN_SEED and len(cal_c) >= MIN_SEED
                    if ok:
                        ultra = np.zeros(T, bool)
                        for ch, cal in ((ch1t, cal_d), (ch2t, cal_c)):
                            tu = conformal(cal, 0.001)
                            if np.isfinite(tu):
                                ultra |= np.isfinite(ch) & (ch > tu)
                        sel = route_select(ch1t, ch2t, cal_c, b, T)
                else:
                    cal = ch1t[a:m][np.isfinite(ch1t[a:m])]
                    ok = len(cal) >= MIN_SEED
                    if ok:
                        tu = conformal(cal, 0.001)
                        ultra = np.isfinite(ch1t) & np.isfinite(tu) & (ch1t > tu)
                        sel = np.zeros(T, np.int64)
                if ok:
                    for beta in BETAS:
                        for tier in TIERS:
                            al = alpha_for(fprv, beta, tier)
                            if kind == "cont":
                                chans = [(conformal(cal_d, al), ch1t),
                                         (conformal(cal_c, al), ch2t)]
                                fire = regulated_fire(
                                    chans, sel, confirm, ultra, b, T, 'conj',
                                    beta, tier == "reg")
                            else:
                                chans = [(conformal(cal, al), ch1t)]
                                fire = regulated_fire(
                                    chans, sel, confirm, ultra, b, T, 'disj',
                                    beta, tier == "reg")
                            fpr, epk, ttds, n_ev = rq4_stats(
                                fire, E, N, hit3, b, T)
                            d = acc[(beta, tier, fam, "PACE")]
                            d["fpr"].append(fpr)
                            d["viol"].append(float(fpr > beta))
                            d["epk"].append(epk)
                            d["ttds"] += ttds
                            d["n_ev"] += n_ev
                            d["n_diag"] += len(ttds)

        # ---------------- baselines
        for label, (full, seed, pool_key, raw) in build_baseline_channels(
                meta, sid, T, b, micro_pools, pools).items():
            if label not in METHODS:
                continue
            if pool_key not in pool_curves:
                pool = np.asarray(raw, np.float64)
                pool = pool[np.isfinite(pool)]
                m2 = int(floor(VAL_FRAC * len(pool)))
                from r26_eval import trim_cal
                fit_seed = trim_cal(pool[:m2])
                val = pool[m2:]
                if len(val) < VAL_MIN or len(fit_seed) < MIN_SEED:
                    pool_curves[pool_key] = None
                else:
                    pool_curves[pool_key] = (
                        fit_seed,
                        {al: float(np.mean(val > conformal(fit_seed, al)))
                         for al in FINE})
            pc = pool_curves[pool_key]
            if pc is None:
                continue
            fit_seed, fprv = pc
            for beta in BETAS:
                for tier in TIERS:
                    al = alpha_for(fprv, beta, tier)
                    chans = [(conformal(fit_seed, al), full)]
                    fire = regulated_fire(
                        chans, np.zeros(T, np.int64), np.ones(T, bool),
                        np.zeros(T, bool), b, T, 'disj', beta,
                        tier == "reg")
                    fpr, epk, ttds, n_ev = rq4_stats(fire, E, N, hit3, b, T)
                    d = acc[(beta, tier, fam, label)]
                    d["fpr"].append(fpr)
                    d["viol"].append(float(fpr > beta))
                    d["epk"].append(epk)
                    d["ttds"] += ttds
                    d["n_ev"] += n_ev
                    d["n_diag"] += len(ttds)

        n += 1
        if n % 200 == 0:
            print(f"[r40] {n} sids {time.time() - t0:.0f}s", flush=True)

    # ---------------- write
    rows = []
    for (beta, tier, fam, method), d in sorted(acc.items(),
                                               key=lambda t: str(t[0])):
        if not d["fpr"]:
            continue
        rows.append(dict(
            beta=beta, tier=tier, dataset_family=fam, method=method,
            n_deployable=len(d["fpr"]),
            mean_fpr=round(float(np.mean(d["fpr"])), 6),
            violation_rate=round(float(np.mean(d["viol"])), 6),
            episodes_per_1k=round(float(np.mean(d["epk"])), 6),
            ttd_median=(round(float(np.median(d["ttds"])), 1)
                        if d["ttds"] else ""),
            diagnosed_frac=(round(d["n_diag"] / d["n_ev"], 6)
                            if d["n_ev"] else "")))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "r40_multibeta_by_family.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---------------- console: matched-family macro per beta/tier
    pace_fams = sorted({fam for (be, ti, fam, me) in acc
                        if me == "PACE" and acc[(be, ti, fam, me)]["fpr"]})
    print(f"\nmatched families (PACE-deployable): {pace_fams}")
    for beta in BETAS:
        print(f"\n== beta={beta} (matched {len(pace_fams)} fams) ==")
        print("method,tier,fpr,viol,diag")
        for method in METHODS:
            for tier in TIERS:
                vals = [acc[(beta, tier, f, method)] for f in pace_fams
                        if acc[(beta, tier, f, method)]["fpr"]]
                if not vals:
                    continue
                fpr = np.mean([np.mean(d["fpr"]) for d in vals])
                vio = np.mean([np.mean(d["viol"]) for d in vals])
                dia = np.mean([d["n_diag"] / max(d["n_ev"], 1) for d in vals])
                print(f"{SHORT[method]},{tier},{fpr:.4f},{vio:.2f},{dia:.3f}")

    print(f"\n[R40-DONE] sids={n} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    run()
