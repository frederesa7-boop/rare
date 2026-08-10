"""R20-4 step 1: three-mode router simulation over the x22 dual-channel exports.

Modes (causal, label-free):
  DRIFT (default)  score = dynamic-anchor channel (ratio_cell_ME), its own cal threshold
  SHADOW           sustained exceedance -> observe; no anchor change yet
  DENSE-FALLBACK   candidate regime NOT self-consistent (high evidence-switching
                   signature) -> switch to the constant-anchor channel (ratio_cell_L_abs)

Candidate self-consistency (boss spec, case-B amended): after SHADOW entry, watch a
V-block; PROMOTE (stay dynamic — the trailing anchor IS the promotion mechanism) iff the
dynamic channel's exceed-rate recovers below THETA_RECOVER; judge DENSE iff the crossing
rate (up-crossings of cal-q95 per 100 steps) exceeds THETA_SWITCH.

Pre-registration basis (NO test-label tuning):
  cal exceed-rate ~ alpha by construction; THETA_RECOVER = 0.25 (5x nominal q95 rate,
  same margin family as R18 SCREEN_MAX); THETA_SWITCH = 2.0 per 100 steps — from the
  published Round19 segment diagnostics: sustained drift forms single mega-segments
  (SWaT normal-seg p99 = 43853 -> crossing rate ~0), dense anomalies form 1-5 step
  segments (crossing rate >> 2/100). FALLBACK_HOLD = 2000 then re-probe.

Also reports the per-stream ORACLE route (labels pick the better pure channel) = routing
ceiling, and both pure channels, on the conformal alpha grid.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R17 = HERE.parent / "codex_round17_score_to_fire_diagnosis"
R18 = HERE.parent / "codex_round18_online_policies"
TIMELINE = R17 / "results" / "timeline"
X22 = HERE / "results" / "x22_scores"
ANA = HERE / "results" / "analysis"
for p in (R17, R18):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from analyze_round17_score_to_fire import (  # noqa: E402
    load_stream, summarize, macro_over_families, write_csv,
)
from analyze_round18_methods import ALPHAS, METRICS, conformal, metrics_row  # noqa: E402

W_FIRE = 500          # rolling exceedance window (drift channel, q95 indicator)
ENTER_SHADOW = 0.5    # exceed-rate to enter SHADOW (R18 stuck signature)
V_BLOCK = 250         # observation block length in SHADOW
THETA_RECOVER = 0.25  # exceed-rate below this in V -> promoted (stay dynamic)
THETA_SWITCH = 2.0    # up-crossings per 100 steps above this in V -> dense fallback
FALLBACK_HOLD = 2000  # steps to stay in dense mode before re-probing


def route_mask(dyn: np.ndarray, con: np.ndarray, a: int, b: int, alpha: float):
    """Causal router; returns fired mask + mode trace fractions."""
    T = len(dyn)
    cal_d = dyn[a:b][np.isfinite(dyn[a:b])]
    cal_c = con[a:b][np.isfinite(con[a:b])]
    if len(cal_d) < 8 or len(cal_c) < 8:
        return None
    tau_d = conformal(cal_d, alpha)
    tau_c = conformal(cal_c, alpha)
    # v2: the routing indicator watches the CONSTANT-anchor channel — the dense-anomaly
    # pathology is invisible from the dynamic channel's own exceedance (its polluted
    # anchor is exactly what suppresses the signal there; v1 measured frac_dense=0 on MSDS)
    ind_thr = float(np.quantile(cal_c, 0.95))
    ind = np.isfinite(con) & (con > ind_thr)

    ring = np.zeros(W_FIRE, np.float64)
    rsum, rpos = 0.0, 0
    fired = np.zeros(T, bool)
    mode = 0              # 0 drift, 1 shadow, 2 dense
    shadow_t0 = -1
    dense_left = 0
    frac = [0, 0, 0]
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
            # v3 saturation guard: a saturated window (rate ~ 1) is a sustained drift
            # block by definition (single mega-segment) — cannot be dense interleaving
            if crate > THETA_SWITCH and vrate < 0.9:
                mode = 2
            elif vrate < THETA_RECOVER:
                mode = 0            # promoted: trailing anchor has absorbed the regime
            else:
                shadow_t0 = t       # keep observing
        elif mode == 2:
            # v3 sticky dense: leave only when the const channel actually CALMS
            # (regime quiet), re-checked on the rolling rate — not on a hold timer
            if rate < THETA_RECOVER:
                mode = 0

        frac[mode] += 1
        if mode == 2:
            s, tau = con[t], tau_c
        else:
            s, tau = dyn[t], tau_d
        fired[t] = bool(np.isfinite(s) and s > tau)
    n = max(T - b, 1)
    return fired, dict(frac_drift=frac[0] / n, frac_shadow=frac[1] / n,
                       frac_dense=frac[2] / n)


def main() -> None:
    t0 = time.time()
    rows = []
    for p in sorted(X22.glob("*__x22_s42.npz")):
        z = np.load(p, allow_pickle=True)
        meta = json.loads(str(z["meta_json"]))
        sid = meta["stream_id"]
        tp = TIMELINE / f"{sid}.npz"
        if not tp.exists():
            continue
        s = load_stream(tp)
        if s is None:
            continue
        a, b = int(meta["a"]), int(meta["b"])
        dyn = np.asarray(z["ratio_cell_ME"], np.float64)
        con = np.asarray(z["ratio_cell_L_abs"], np.float64)
        fe = (np.arange(len(dyn)) >= b)
        base = dict(dataset_family=meta["dataset_family"], stream_id=sid)
        confirm = (np.asarray(s["raw_confirm"], bool) | np.asarray(s["head_confirm"], bool)
                   | np.asarray(s["morph_confirm"], bool))
        cal_d_all = dyn[a:b][np.isfinite(dyn[a:b])]
        cal_c_all = con[a:b][np.isfinite(con[a:b])]
        ultra = np.zeros(len(dyn), bool)
        if len(cal_d_all) >= 8:
            tu = conformal(cal_d_all, 0.001)
            ultra |= np.isfinite(dyn) & np.isfinite(tu) & (dyn > tu)
        if len(cal_c_all) >= 8:
            tu = conformal(cal_c_all, 0.001)
            ultra |= np.isfinite(con) & np.isfinite(tu) & (con > tu)
        for alpha in ALPHAS:
            r = route_mask(dyn, con, a, b, alpha)
            if r is None:
                continue
            fired, tr = r
            rows.append({**base, "method": "router", "alpha": alpha,
                         **metrics_row(s, fired & fe), **tr})
            # FULL assembled method: routed channel + F1 confirm layer + ultra escape
            rows.append({**base, "method": "router_F1", "alpha": alpha,
                         **metrics_row(s, ((fired & confirm) | (fired & ultra)) & fe), **tr})
            # pure channels + per-stream oracle route (labels used: ceiling only)
            puremasks = {}
            for name, sc in (("pure_dynamic", dyn), ("pure_const", con)):
                cal = sc[a:b][np.isfinite(sc[a:b])]
                if len(cal) < 8:
                    continue
                tau = conformal(cal, alpha)
                m = np.isfinite(sc) & (sc > tau) & fe
                puremasks[name] = m
                rows.append({**base, "method": name, "alpha": alpha,
                             **metrics_row(s, m)})
            if len(puremasks) == 2:
                m1 = metrics_row(s, puremasks["pure_dynamic"])
                m2 = metrics_row(s, puremasks["pure_const"])
                pick = m1 if m1["jdl_f1_at_3"] >= m2["jdl_f1_at_3"] else m2
                rows.append({**base, "method": "oracle_route", "alpha": alpha, **pick})

    ANA.mkdir(parents=True, exist_ok=True)
    fam = summarize(rows, ("dataset_family", "method", "alpha"),
                    METRICS + ("frac_dense", "frac_drift"))
    write_csv(ANA / "r204_router_by_family.csv", fam)
    write_csv(ANA / "r204_router_macro.csv",
              macro_over_families(fam, ("method", "alpha"),
                                  METRICS + ("frac_dense", "frac_drift")))
    print(f"rows={len(rows)} elapsed={time.time() - t0:.0f}s -> {ANA}")


if __name__ == "__main__":
    main()
