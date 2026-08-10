# -*- coding: utf-8 -*-
"""R35: complete RQ4 locked-deployment replay under the UNIFIED calibration
cleaning protocol (PACE fit-segment cal trimmed via NaN-injection, matching
the baselines' trim_cal; see r34_unified_full.py).

Protocol (identical to r30_deploy): chronological normal reference [a:b) split
fit=[a:m), val=[m:b), m=a+floor(0.67*(b-a)); alpha* = largest fine-grid alpha
with FPR_val<=beta(0.05) using thresholds from the FIT segment; alpha* frozen,
one future replay on t>=b; streams with <80 finite val points are val_short
(no deployable point).  Baselines use the r30 67/33 pool split (memoized).

Per stream test metrics (all restricted to t>=b, v2 labels):
  fpr        realised FPR_N
  violation  1[fpr > beta]
  epk        false-alarm episodes per 1k normal steps: maximal contiguous runs
             of (fire & N), * 1000 / |N|
  TTD        per event (maximal contiguous E-run): steps from event start to
             the first fired step whose Top-3 contains the true root; events
             never so diagnosed contribute no TTD but are counted
  |fpr-a*|   deviation between realised FPR and the selected nominal level

Family aggregation: stream means (violation -> rate); TTD pooled over the
family's diagnosed events -> median + diagnosed fraction.  Macro = mean over
families with a deployable point.

Writes results/r35_rq4_by_family.csv + console summary.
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
from r29_edr import event_ids, MIN_SEED  # noqa: E402
from r30_deploy import (load_pace, pace_deploy, baseline_deploy,  # noqa: E402
                        load_micro_pools, build_baseline_channels)
from r34_unified_full import nan_trim  # noqa: E402

BETA = 0.05
VAL_FRAC = 0.67
FAMS = ('SWaT', 'MSDS', 'Eadro', 'GAIA', 'Nonlinear', 'RCAEval', 'DejaVu',
        'PetShop', 'Nezha', 'WADI', 'LEMMA')
METHODS = ("PACE", "TSAD-TranAD", "TSAD-CATCH", "TSAD-TFMAE",
           "Domain-BOCPD", "Domain-MTGFlow", "Domain-D3R")


def rq4_stats(fire, E, N, hit3, b, T):
    fe = np.arange(T) >= b
    fire = np.asarray(fire, bool) & fe
    Ef = np.asarray(E, bool) & fe
    Nf = np.asarray(N, bool) & fe
    h3 = np.asarray(hit3, bool)
    nN = max(int(Nf.sum()), 1)
    fpr = float((fire & Nf).sum()) / nN
    fn = fire & Nf
    episodes = int((fn & ~np.r_[False, fn[:-1]]).sum())
    epk = 1000.0 * episodes / nN
    eid, n_ev = event_ids(Ef)
    ttds = []
    for e in range(n_ev):
        idx = np.flatnonzero(eid == e)
        ok = idx[fire[idx] & h3[idx]]
        if ok.size:
            ttds.append(int(ok[0] - idx[0]))
    return fpr, epk, ttds, n_ev


def run():
    t0 = time.time()
    micro_pools, pools = load_micro_pools()

    acc = defaultdict(lambda: dict(fpr=[], dev=[], epk=[], viol=[],
                                   ttds=[], n_ev=0, n_diag=0))
    valshort = defaultdict(int)
    present = defaultdict(set)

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
        fe = np.arange(T) >= b
        E = np.asarray(s["E"], bool)
        N = np.asarray(s["N"], bool)
        if (E & fe).sum() == 0 or (N & fe).sum() == 0:
            continue
        hit3 = np.asarray(s["hit3"], bool)
        confirm = (np.asarray(s0["raw_confirm"], bool)
                   | np.asarray(s0["head_confirm"], bool)
                   | np.asarray(s0["morph_confirm"], bool))

        # -------- PACE (unified trim on the FIT segment [a:m))
        pace = load_pace(sid, T)
        if pace is not None:
            kind, ch1, ch2 = pace
            ch1t = nan_trim(ch1, a, m)
            ch2t = nan_trim(ch2, a, m) if ch2 is not None else None
            present[(fam, "PACE")].add(sid)
            dep = pace_deploy(kind, ch1t, ch2t, confirm, a, m, b, T)
            if dep is None:
                valshort[(fam, "PACE")] += 1
            else:
                alpha_star, _vf, _fv, tfire = dep
                fpr, epk, ttds, n_ev = rq4_stats(tfire, E, N, hit3, b, T)
                d = acc[(fam, "PACE")]
                d["fpr"].append(fpr)
                d["dev"].append(abs(fpr - alpha_star))
                d["epk"].append(epk)
                d["viol"].append(float(fpr > BETA))
                d["ttds"] += ttds
                d["n_ev"] += n_ev
                d["n_diag"] += len(ttds)

        # -------- baselines (r30 machinery, already trimmed)
        for label, (full, seed, pool_key, raw) in build_baseline_channels(
                meta, sid, T, b, micro_pools, pools).items():
            present[(fam, label)].add(sid)
            bd = baseline_deploy(pool_key, raw)
            if bd is None:
                valshort[(fam, label)] += 1
                continue
            alpha_star, _vf, fit_seed, _fv = bd
            tau = conformal(fit_seed, alpha_star)
            fire = np.isfinite(full) & (full > tau) & fe
            fpr, epk, ttds, n_ev = rq4_stats(fire, E, N, hit3, b, T)
            d = acc[(fam, label)]
            d["fpr"].append(fpr)
            d["dev"].append(abs(fpr - alpha_star))
            d["epk"].append(epk)
            d["viol"].append(float(fpr > BETA))
            d["ttds"] += ttds
            d["n_ev"] += n_ev
            d["n_diag"] += len(ttds)

        n += 1
        if n % 300 == 0:
            print(f"[r35] {n} sids {time.time() - t0:.0f}s", flush=True)

    # -------- aggregate
    rows = []
    for fam in FAMS:
        for method in METHODS:
            key = (fam, method)
            if key not in present:
                continue
            d = acc[key]
            has = len(d["fpr"]) > 0
            rows.append(dict(
                dataset_family=fam, method=method,
                n_streams=len(present[key]),
                n_deployable=len(d["fpr"]),
                n_val_short=valshort[key],
                mean_fpr=round(float(np.mean(d["fpr"])), 6) if has else "",
                mean_dev=round(float(np.mean(d["dev"])), 6) if has else "",
                violation_rate=round(float(np.mean(d["viol"])), 6) if has else "",
                episodes_per_1k=round(float(np.mean(d["epk"])), 6) if has else "",
                ttd_median=(round(float(np.median(d["ttds"])), 1)
                            if d["ttds"] else ""),
                diagnosed_frac=(round(d["n_diag"] / d["n_ev"], 6)
                                if d["n_ev"] else ""),
                n_events=d["n_ev"]))
    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(OUT / "r35_rq4_by_family.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # -------- console: macro summary over families with deployable points
    print("\n== R35 RQ4 macro (mean over families with a deployable point) ==")
    print("method,n_fams,mean_fpr,mean|fpr-a*|,violation_rate,episodes/1k,"
          "ttd_median(pooled fam medians),diag_frac")
    for method in METHODS:
        fams = [f for f in FAMS if acc[(f, method)]["fpr"]]
        mf = np.mean([np.mean(acc[(f, method)]["fpr"]) for f in fams])
        md = np.mean([np.mean(acc[(f, method)]["dev"]) for f in fams])
        mv = np.mean([np.mean(acc[(f, method)]["viol"]) for f in fams])
        me = np.mean([np.mean(acc[(f, method)]["epk"]) for f in fams])
        meds = [np.median(acc[(f, method)]["ttds"]) for f in fams
                if acc[(f, method)]["ttds"]]
        mt = float(np.median(meds)) if meds else float("nan")
        dfr = np.mean([acc[(f, method)]["n_diag"] /
                       max(acc[(f, method)]["n_ev"], 1) for f in fams])
        print(f"{method},{len(fams)},{mf:.4f},{md:.4f},{mv:.4f},{me:.2f},"
              f"{mt:.1f},{dfr:.4f}")

    print("\n== per-family PACE detail ==")
    for fam in FAMS:
        d = acc[(fam, "PACE")]
        if d["fpr"]:
            med = np.median(d["ttds"]) if d["ttds"] else float("nan")
            print(f"  {fam}: fpr={np.mean(d['fpr']):.4f} "
                  f"viol={np.mean(d['viol']):.3f} epk={np.mean(d['epk']):.2f} "
                  f"ttd_med={med:.1f} diag={d['n_diag']}/{d['n_ev']}")
        else:
            print(f"  {fam}: no deployable point "
                  f"(val_short={valshort[(fam, 'PACE')]})")

    print(f"\n[R35-DONE] sids={n} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    run()
