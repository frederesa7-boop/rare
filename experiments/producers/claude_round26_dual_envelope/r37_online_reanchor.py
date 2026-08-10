# -*- coding: utf-8 -*-
"""R37: deployment replay with the R18 L4 online layer (safe-buffer adaptive
threshold + stuck-open drift re-anchor) ported onto the A3-E mainline — and,
for fairness, onto every baseline gate.

Protocol = r35 unchanged up to the frozen alpha*: unified trimming, fit=[a:m)
/ val=[m:b) split, alpha* = largest grid level with FPR_val<=beta (static
selection, so the delta vs r35 is attributable purely to the ONLINE layer that
runs on the test region t>=b).

Online layer (constants verbatim from codex_round18_online_policies):
  adaptive safe buffer   absorb a channel value when the final action did not
                         fire, the value is below the channel's fit q0.90, and
                         >=5 steps passed since the last fire; every 50 steps
                         tau = conformal(fit_cal ∪ buffer, alpha*), clipped to
                         [tau_base, tau_base + 3*IQR]  (threshold only rises,
                         boundedly, tracking benign drift)
  L4 stuck-open reanchor rolling 500-step window of the FINAL action; if fire
                         rate > 50%: sustained-drift candidate.  Re-anchor ONLY
                         if <8% of the window's routed-channel values are
                         fit-lookalike (<= fit q0.90) — a broken normal model
                         shifts everything up, a dense-anomaly stream keeps
                         near-cal values between incidents — and the window
                         contains no ultra-level excursion (escape guard).
                         Action: dump the window into the buffer, recompute
                         tau with the wider clip [tau_base, tau_base+10*IQR],
                         500-step cooldown.

PACE continuous adapter: the three-mode router (route_r204 logic, verbatim
constants) is reimplemented with per-channel time-varying taus; router
indicator, ultra levels, and confirm masks stay static.  PACE case adapter and
all baselines use the single-channel version.  --selfcheck verifies that with
the online layer disabled the reimplementation reproduces r30's static fire
masks exactly on sample streams.

Writes results/r37_reanchor_by_family.csv + console comparison vs r35.
"""
from __future__ import annotations

import argparse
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
from r30_deploy import (load_pace, pace_deploy, baseline_deploy,  # noqa: E402
                        load_micro_pools, build_baseline_channels,
                        pace_cont_fire, pace_micro_fire)
from r34_unified_full import nan_trim  # noqa: E402
from r35_rq4_full import rq4_stats  # noqa: E402

BETA = 0.05
VAL_FRAC = 0.67
VAL_MIN = 80
FINE = tuple(round(float(x), 10) for x in np.geomspace(0.002, 0.30, 24))
FAMS = ('SWaT', 'MSDS', 'Eadro', 'GAIA', 'Nonlinear', 'RCAEval', 'DejaVu',
        'PetShop', 'Nezha', 'WADI', 'LEMMA')
METHODS = ("PACE", "TSAD-TranAD", "TSAD-CATCH", "TSAD-TFMAE",
           "Domain-BOCPD", "Domain-MTGFlow", "Domain-D3R")

# ---- R18 constants (verbatim)
SAFE_Q = 0.90
FIRE_GAP = 5
BUF_MAX = 1000
UPDATE_EVERY = 50
CLIP_IQR = 3.0
SO_W = 500
SO_MAX = 0.5
SO_CLIP_IQR = 10.0
SO_COOLDOWN = 500
SO_NORMLIKE = 0.08
# ---- route_r204 constants (verbatim)
W_FIRE = 500
ENTER_SHADOW = 0.5
V_BLOCK = 250
THETA_RECOVER = 0.25
THETA_SWITCH = 2.0


class ChanAdapt:
    """Per-channel adaptive threshold with safe buffer + L4 re-anchor."""

    def __init__(self, cal, alpha):
        self.cal_sorted = np.sort(np.asarray(cal, np.float64))
        self.alpha = float(alpha)
        self.tau_base = conformal(self.cal_sorted, alpha)
        q75, q25 = np.quantile(self.cal_sorted, [0.75, 0.25])
        self.iqr = max(float(q75 - q25), 1e-9)
        self.tau_hi = self.tau_base + CLIP_IQR * self.iqr
        self.tau_hi_so = self.tau_base + SO_CLIP_IQR * self.iqr
        self.q90 = float(np.quantile(self.cal_sorted, SAFE_Q))
        self.tau = self.tau_base
        self.buf = np.empty(BUF_MAX, np.float64)
        self.bn = 0
        self.bpos = 0

    def push(self, v):
        self.buf[self.bpos] = v
        self.bpos = (self.bpos + 1) % BUF_MAX
        self.bn = min(self.bn + 1, BUF_MAX)

    def refit(self, hi):
        comb = np.concatenate([self.cal_sorted, self.buf[:self.bn]])
        self.tau = min(max(conformal(comb, self.alpha), self.tau_base), hi)


def online_fire(chans, route_sel, confirm, ultra, b, T, action, online=True):
    """Causal replay with per-channel adaptive taus + L4 stuck-open re-anchor.

    chans: list of ChanAdapt paired with their score arrays [(ad, sc), ...]
    route_sel: array [T] of channel index selected at t (router output;
               all-zeros for single-channel gates)
    action: 'conj'  a = b ∧ (confirm ∨ ultra)   (continuous adapter)
            'disj'  a = (b ∧ confirm) ∨ ultra   (case adapter / with
                    confirm=all-True, ultra=all-False -> plain baseline b)
    """
    fire = np.zeros(T, bool)
    fire_ring = np.zeros(SO_W, np.float64)
    val_ring = np.full(SO_W, np.nan, np.float64)
    ch_ring = np.full(SO_W, -1, np.int64)
    fsum = 0.0
    spos = 0
    so_cool = 0
    last_fire = -10**9
    n_reanchor = 0
    for t in range(b, T):
        ci = int(route_sel[t])
        ad, sc = chans[ci]
        v = sc[t]
        crossed = bool(np.isfinite(v) and v > ad.tau)
        if action == 'conj':
            f = crossed and (confirm[t] or ultra[t])
        else:
            f = (crossed and confirm[t]) or bool(ultra[t])
        fire[t] = f
        if f:
            last_fire = t
        if not online:
            continue
        # ---- safe-buffer absorption + periodic refit (per routed channel)
        if np.isfinite(v) and (not f) and v < ad.q90 and (t - last_fire) > FIRE_GAP:
            ad.push(v)
        if ad.bn and (t - b) % UPDATE_EVERY == 0:
            ad.refit(ad.tau_hi)
        # ---- L4 stuck-open detector on the FINAL action
        fsum += float(f) - fire_ring[spos]
        fire_ring[spos] = float(f)
        if np.isfinite(v):
            val_ring[spos] = v
            ch_ring[spos] = ci
        spos = (spos + 1) % SO_W
        if so_cool > 0:
            so_cool -= 1
        elif fsum / SO_W > SO_MAX and (t - b) >= SO_W:
            sel = (ch_ring == ci) & np.isfinite(val_ring)
            wv = val_ring[sel]
            if len(wv):
                normlike = float((wv <= ad.q90).mean())
                if normlike < SO_NORMLIKE and not bool(ultra[
                        max(t - SO_W, b):t + 1].any()):
                    for x in wv[-BUF_MAX:]:
                        ad.push(x)
                    ad.refit(ad.tau_hi_so)
                    n_reanchor += 1
            so_cool = SO_COOLDOWN
    return fire, n_reanchor


def route_select(dyn, con, cal_c, b, T):
    """route_r204 mode machine (verbatim constants); returns sel[T] in {0,1}
    with 0=dynamic, 1=constant.  Indicator threshold is static (fit q95)."""
    ind_thr = float(np.quantile(cal_c, 0.95))
    ind = np.isfinite(con) & (con > ind_thr)
    ring = np.zeros(W_FIRE, np.float64)
    rsum, rpos = 0.0, 0
    sel = np.zeros(T, np.int64)
    mode = 0
    shadow_t0 = -1
    for t in range(b, T):
        x = float(ind[t])
        rsum += x - ring[rpos]
        ring[rpos] = x
        rpos = (rpos + 1) % W_FIRE
        rate = rsum / W_FIRE
        if mode == 0 and rate > ENTER_SHADOW:
            mode, shadow_t0 = 1, t
        elif mode == 1 and t - shadow_t0 >= V_BLOCK:
            v = ind[t - V_BLOCK:t]
            vrate = float(v.mean())
            cross = int(np.diff(v.astype(np.int8)).clip(min=0).sum())
            crate = cross * 100.0 / V_BLOCK
            if crate > THETA_SWITCH and vrate < 0.9:
                mode = 2
            elif vrate < THETA_RECOVER:
                mode = 0
            else:
                shadow_t0 = t
        elif mode == 2:
            if rate < THETA_RECOVER:
                mode = 0
        sel[t] = 1 if mode == 2 else 0
    return sel


def pace_online_fire(kind, ch1, ch2, confirm, a, m, b, T, alpha, online):
    """A3-E mainline final action with the online layer; cal = fit [a:m)."""
    if kind == "cont":
        cal_d = ch1[a:m][np.isfinite(ch1[a:m])]
        cal_c = ch2[a:m][np.isfinite(ch2[a:m])]
        if len(cal_d) < MIN_SEED or len(cal_c) < MIN_SEED:
            return None, 0
        ultra = np.zeros(T, bool)
        for ch, cal in ((ch1, cal_d), (ch2, cal_c)):
            tu = conformal(cal, 0.001)
            if np.isfinite(tu):
                ultra |= np.isfinite(ch) & (ch > tu)
        sel = route_select(ch1, ch2, cal_c, b, T)
        chans = [(ChanAdapt(cal_d, alpha), ch1), (ChanAdapt(cal_c, alpha), ch2)]
        return online_fire(chans, sel, confirm, ultra, b, T, 'conj', online)
    cal = ch1[a:m][np.isfinite(ch1[a:m])]
    if len(cal) < MIN_SEED:
        return None, 0
    tu = conformal(cal, 0.001)
    ultra = np.isfinite(ch1) & np.isfinite(tu) & (ch1 > tu)
    chans = [(ChanAdapt(cal, alpha), ch1)]
    sel = np.zeros(T, np.int64)
    return online_fire(chans, sel, confirm, ultra, b, T, 'disj', online)


def baseline_online_fire(full, fit_seed, b, T, alpha, online):
    """Baseline conformal gate with the same online layer (no confirm/ultra)."""
    chans = [(ChanAdapt(fit_seed, alpha), full)]
    sel = np.zeros(T, np.int64)
    confirm = np.ones(T, bool)
    ultra = np.zeros(T, bool)
    return online_fire(chans, sel, confirm, ultra, b, T, 'disj', online)


def selfcheck():
    """Online layer OFF must reproduce r30's static fire masks on the test
    region for the first continuous and first case stream."""
    done = {"cont": False, "micro": False}
    for p in sorted(TIMELINE.glob("*.npz")):
        s0 = load_stream(p)
        if s0 is None or s0["meta"]["dataset_family"] == "Lotka":
            continue
        meta = s0["meta"]
        sid = meta["stream_id"]
        a, b = int(meta["a"]), int(meta["b"])
        T = len(s0["ratio_score"])
        m = a + int(floor(VAL_FRAC * (b - a)))
        confirm = (np.asarray(s0["raw_confirm"], bool)
                   | np.asarray(s0["head_confirm"], bool)
                   | np.asarray(s0["morph_confirm"], bool))
        pace = load_pace(sid, T)
        if pace is None:
            continue
        kind, ch1, ch2 = pace
        if done["cont" if kind == "cont" else "micro"]:
            continue
        ch1t = nan_trim(ch1, a, m)
        ch2t = nan_trim(ch2, a, m) if ch2 is not None else None
        alpha = FINE[10]
        if kind == "cont":
            ref = pace_cont_fire(ch1t, ch2t, confirm, a, m, alpha)
        else:
            ref = pace_micro_fire(ch1t, confirm, a, m, alpha, m)
        got, _ = pace_online_fire(kind, ch1t, ch2t, confirm, a, m, b, T,
                                  alpha, online=False)
        fe = np.arange(T) >= b
        same = bool(np.array_equal(ref[fe] if ref is not None else None,
                                   got[fe] if got is not None else None))
        print(f"[SELFCHECK] {kind} sid={sid}: static-equivalence on t>=b: "
              f"{'PASS' if same else 'FAIL'} "
              f"(diff={int((ref[fe] != got[fe]).sum()) if not same else 0})")
        done["cont" if kind == "cont" else "micro"] = True
        if all(done.values()):
            return


def run():
    t0 = time.time()
    micro_pools, pools = load_micro_pools()
    acc = defaultdict(lambda: dict(fpr=[], dev=[], epk=[], viol=[],
                                   ttds=[], n_ev=0, n_diag=0, n_re=0))
    valshort = defaultdict(int)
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

        # -------- PACE: static alpha* from r35 protocol, then ONLINE test replay
        pace = load_pace(sid, T)
        if pace is not None:
            kind, ch1, ch2 = pace
            ch1t = nan_trim(ch1, a, m)
            ch2t = nan_trim(ch2, a, m) if ch2 is not None else None
            dep = pace_deploy(kind, ch1t, ch2t, confirm, a, m, b, T)
            if dep is None:
                valshort[(fam, "PACE")] += 1
            else:
                alpha_star = dep[0]
                tfire, n_re = pace_online_fire(kind, ch1t, ch2t, confirm,
                                               a, m, b, T, alpha_star, True)
                if tfire is not None:
                    fpr, epk, ttds, n_ev = rq4_stats(tfire, E, N, hit3, b, T)
                    d = acc[(fam, "PACE")]
                    d["fpr"].append(fpr)
                    d["dev"].append(abs(fpr - alpha_star))
                    d["epk"].append(epk)
                    d["viol"].append(float(fpr > BETA))
                    d["ttds"] += ttds
                    d["n_ev"] += n_ev
                    d["n_diag"] += len(ttds)
                    d["n_re"] += n_re

        # -------- baselines: same online layer on their score streams
        for label, (full, seed, pool_key, raw) in build_baseline_channels(
                meta, sid, T, b, micro_pools, pools).items():
            bd = baseline_deploy(pool_key, raw)
            if bd is None:
                valshort[(fam, label)] += 1
                continue
            alpha_star, _vf, fit_seed, _fv = bd
            tfire, n_re = baseline_online_fire(full, fit_seed, b, T,
                                               alpha_star, True)
            fpr, epk, ttds, n_ev = rq4_stats(tfire, E, N, hit3, b, T)
            d = acc[(fam, label)]
            d["fpr"].append(fpr)
            d["dev"].append(abs(fpr - alpha_star))
            d["epk"].append(epk)
            d["viol"].append(float(fpr > BETA))
            d["ttds"] += ttds
            d["n_ev"] += n_ev
            d["n_diag"] += len(ttds)
            d["n_re"] += n_re

        n += 1
        if n % 300 == 0:
            print(f"[r37] {n} sids {time.time() - t0:.0f}s", flush=True)

    # -------- write + console vs r35
    rows = []
    for fam in FAMS:
        for method in METHODS:
            d = acc[(fam, method)]
            if not d["fpr"]:
                continue
            rows.append(dict(
                dataset_family=fam, method=method,
                n_deployable=len(d["fpr"]),
                mean_fpr=round(float(np.mean(d["fpr"])), 6),
                mean_dev=round(float(np.mean(d["dev"])), 6),
                violation_rate=round(float(np.mean(d["viol"])), 6),
                episodes_per_1k=round(float(np.mean(d["epk"])), 6),
                ttd_median=(round(float(np.median(d["ttds"])), 1)
                            if d["ttds"] else ""),
                diagnosed_frac=(round(d["n_diag"] / d["n_ev"], 6)
                                if d["n_ev"] else ""),
                n_reanchors=d["n_re"]))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "r37_reanchor_by_family.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    r35 = {}
    with open(OUT / "r35_rq4_by_family.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["mean_fpr"]:
                r35[(r["dataset_family"], r["method"])] = (
                    float(r["mean_fpr"]), float(r["violation_rate"]),
                    float(r["episodes_per_1k"]),
                    float(r["diagnosed_frac"]) if r["diagnosed_frac"] else np.nan)

    print("\n== PACE per-family: static (r35) -> +online reanchor (r37) ==")
    print("family,fpr_static,fpr_online,viol_static,viol_online,"
          "diag_static,diag_online,n_reanchors")
    for fam in FAMS:
        d = acc[(fam, "PACE")]
        if not d["fpr"]:
            continue
        s35 = r35.get((fam, "PACE"))
        print(f"{fam},{s35[0]:.3f},{np.mean(d['fpr']):.3f},"
              f"{s35[1]:.2f},{np.mean(d['viol']):.2f},"
              f"{s35[3]:.3f},{d['n_diag']/max(d['n_ev'],1):.3f},{d['n_re']}")

    print("\n== macro (families with deployable point): static -> online ==")
    print("method,fpr_s,fpr_o,viol_s,viol_o,epk_s,epk_o,diag_s,diag_o")
    for method in METHODS:
        fams = [f for f in FAMS if acc[(f, method)]["fpr"]]
        if not fams:
            continue
        fo = np.mean([np.mean(acc[(f, method)]["fpr"]) for f in fams])
        vo = np.mean([np.mean(acc[(f, method)]["viol"]) for f in fams])
        eo = np.mean([np.mean(acc[(f, method)]["epk"]) for f in fams])
        do = np.mean([acc[(f, method)]["n_diag"] /
                      max(acc[(f, method)]["n_ev"], 1) for f in fams])
        fs = np.mean([r35[(f, method)][0] for f in fams if (f, method) in r35])
        vs = np.mean([r35[(f, method)][1] for f in fams if (f, method) in r35])
        es = np.mean([r35[(f, method)][2] for f in fams if (f, method) in r35])
        ds = np.nanmean([r35[(f, method)][3] for f in fams if (f, method) in r35])
        print(f"{method},{fs:.3f},{fo:.3f},{vs:.2f},{vo:.2f},"
              f"{es:.1f},{eo:.1f},{ds:.3f},{do:.3f}")

    print(f"\n[R37-DONE] sids={n} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    if args.selfcheck:
        selfcheck()
    else:
        run()
