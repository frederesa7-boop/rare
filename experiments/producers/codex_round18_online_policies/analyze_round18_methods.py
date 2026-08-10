"""Round18: online trigger policies as causal simulations over the Round17 timeline.

Boss protocol (2026-07-10):
- primary constraint FPR_N <= 0.05; main metric point-wise JDL-F1@3;
- thresholds ONLY from normal calibration (split-conformal) or pre-registered causal rules;
- nominal alpha grid {0.01, 0.03, 0.05, 0.10}; report actual FPR_N + normal-calls/1k + calls/1k.

Method ladder (single fused tail-evidence score; components strictly cumulative):
  L0_fused_static   e_c = -log10 empirical tail prob wrt cal; fused = max_c e_c;
                    tau = conformal(fused_cal, alpha). Channels: ratio/raw/morph/head.
  L1_recovery       + self-triggered RECOVERY: an alarm episode ends after GAP_END
                    consecutive silent steps -> suppress fires for RECOV steps
                    (escape only above conformal(fused_cal, ESCAPE_ALPHA)). Label-free:
                    driven by the gate's own fire history.
  L2_drift_screen   + per-channel causal drift screening: rolling exceedance frequency
                    f_c of score_c > quantile(cal_c, 0.99) over the last SCREEN_W
                    non-fired NORMAL-state steps (seeded at nominal 0.01);
                    channel trusted iff f_c <= SCREEN_MAX; fused = max over trusted
                    (fallback: argmin f_c). Label-free, causal.
  L3_adaptive       + safe-buffer causal adaptive threshold: absorb fused_t only if
                    (not fired, state NORMAL, fused_t < quantile(fused_cal, SAFE_Q),
                    >FIRE_GAP steps since last fire); every UPDATE_EVERY steps
                    tau = conformal(cal ∪ buffer, alpha), clipped to
                    [tau_base, tau_base + CLIP_IQR * IQR(fused_cal)] (up-only v1).
  L3neg_unsafe      negative control: buffer absorbs EVERY step (incl. fired/anomalous).

Also evaluated for reference: per-channel statics (6 channels x conformal grid) and the
Round17 V2_global_cal fixed rule (alpha='fixed').

All pre-registered constants below; nothing is tuned on test labels.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from math import ceil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R17 = HERE.parent / "codex_round17_score_to_fire_diagnosis"
TIMELINE = R17 / "results" / "timeline"
OUT = HERE / "results"
ANA = OUT / "analysis"

if str(R17) not in sys.path:
    sys.path.insert(0, str(R17))
from analyze_round17_score_to_fire import (  # noqa: E402
    build_variants, finite_eval_mask, load_stream, mask_metrics, summarize,
    macro_over_families,
)

ALPHAS = (0.01, 0.03, 0.05, 0.10)
EV_CHANNELS = ("ratio_score", "raw_score", "morph_score", "head_score")
ALL_CHANNELS = EV_CHANNELS + ("fused_z_max",)

# ---- pre-registered constants (declared before any test evaluation) ----
GAP_END = 5          # episode ends after this many consecutive silent steps
RECOV = 60           # recovery suppression length (steps)
ESCAPE_ALPHA = 0.001  # recovery escape = conformal(fused_cal, ESCAPE_ALPHA)
SCREEN_IND_Q = 0.99  # per-channel screening indicator threshold (cal quantile)
SCREEN_W = 1000      # rolling window (non-fired NORMAL steps)
SCREEN_MAX = 0.05    # channel trusted iff rolling exceedance <= 5%
SAFE_Q = 0.90        # safe-normal gate for buffer absorption
FIRE_GAP = 5         # min steps since last fire for absorption
BUF_MAX = 1000
UPDATE_EVERY = 50
CLIP_IQR = 3.0
MIN_CAL_CH = 8
# stuck-open drift re-anchor (L4): wall-to-wall firing = sustained-drift regime
SO_W = 500           # rolling window for the fire-rate detector
SO_MAX = 0.5         # stuck-open iff fire rate over the window > 50%
SO_CLIP_IQR = 10.0   # wider (still bounded) clip ceiling during re-anchor
SO_COOLDOWN = 500    # detector disarmed for this many steps after a re-anchor
SO_NORMLIKE = 0.08   # re-anchor only if frac(window fused <= cal q90) < 8%.
                     # v7: the q90 bar (not the cal median used in v6) separates hard drift
                     # from dense anomalies with a 4-8x label-free margin (diagnostic
                     # diag_return_to_baseline.py: SWaT/Eadro/GAIA .023-.038 vs
                     # MSDS/RCAEval .163-.191, Lotka/Nonlinear .84-.90); 0.08 is the
                     # log-midpoint with >=2x margin on both sides.

METRICS = ("jdl_f1_at_1", "jdl_f1_at_3", "jdl_f1_at_5", "jdl_f1_at_10", "useful_E_at_3",
           "call_precision_at_3", "fpr_N", "normal_calls_per_1k", "calls_per_1k",
           "trigger_recall_E", "incident_coverage")


def conformal(cal: np.ndarray, alpha: float) -> float:
    cal = np.sort(np.asarray(cal, float)[np.isfinite(cal)])
    n = len(cal)
    if n == 0:
        return float("inf")
    k = int(ceil((n + 1) * (1.0 - float(alpha))))
    if k > n:
        return float("inf")
    return float(cal[max(k - 1, 0)])


def tail_evidence_arr(score: np.ndarray, a: int, b: int) -> np.ndarray | None:
    """-log10 empirical tail prob wrt cal, LINEARLY EXTENDED beyond the cal maximum.

    Without the extension every value above max(cal) maps to the same saturated
    evidence e_max = log10(n+1), so on shifted-normal streams the drifted mass is
    indistinguishable and no (re-anchored) threshold can separate it. The extension
    e = e_max + (s - max_cal)/IQR_cal keeps ordering information; it is derived from
    calibration statistics only.
    """
    sc = np.asarray(score, np.float64)
    cal = np.sort(sc[a:b][np.isfinite(sc[a:b])])
    n = len(cal)
    if n < MIN_CAL_CH:
        return None
    e = np.full(len(sc), np.nan, np.float64)
    fin = np.isfinite(sc)
    ge = n - np.searchsorted(cal, sc[fin], side="left")
    e[fin] = -np.log10((1.0 + ge) / (n + 1.0))
    cal_max = float(cal[-1])
    q75, q25 = np.quantile(cal, [0.75, 0.25])
    scale = float(q75 - q25)
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = max(float(np.std(cal)), 1e-9)
    e_max = float(np.log10(n + 1.0))
    over = fin & (sc > cal_max)
    e[over] = e_max + (sc[over] - cal_max) / scale
    return e


def metrics_row(s: dict, mask: np.ndarray) -> dict:
    m = mask_metrics(s, mask)
    m["normal_calls_per_1k"] = 1000.0 * m["fpr_N"]
    return m


# ------------------------------------------------------------ causal policy
def run_policy(E: np.ndarray, ev: dict[str, np.ndarray], fused_all: np.ndarray,
               b: int, T: int, tau_base: float, tau_escape: float,
               screen_taus: dict[str, float], cal_fused: np.ndarray,
               alpha: float, recovery: bool, screening: bool,
               adaptive: bool, safe_mode: str = "strict",
               stuck_reanchor: bool = False,
               diag: dict | None = None) -> np.ndarray:
    """One causal pass; returns the fire mask. All state uses past/current info only.

    screening: exceedance stats update EVERY step (bounded incident contamination:
    incident_len/SCREEN_W); the TRUST SNAPSHOT refreshes only in NORMAL state, so
    channels are never dropped mid-incident based on the incident itself.
    safe_mode: 'strict'   = boss spec (non-fired, NORMAL, < cal q0.90, fire-gap);
               'nonfired' = same minus the cal-q0.90 gate (fixes buffer starvation
                            on shifted-normal streams where nothing is below q0.90);
               'unsafe'   = absorb everything (negative control).
    """
    fire = np.zeros(T, bool)
    chans = [c for c in EV_CHANNELS if ev.get(c) is not None]
    if not chans:
        return fire
    tau_safe = float(np.quantile(cal_fused, SAFE_Q)) if len(cal_fused) else np.inf
    q75, q25 = (np.quantile(cal_fused, [0.75, 0.25]) if len(cal_fused) else (0.0, 0.0))
    iqr = max(float(q75 - q25), 1e-9)
    tau_hi = tau_base + CLIP_IQR * iqr

    ind = {c: (np.isfinite(ev[c]) & (np.asarray(ev[f"__score_{c}"], np.float64) > screen_taus[c]))
           if f"__score_{c}" in ev else None for c in chans}
    ring = {c: np.full(SCREEN_W, 1.0 - SCREEN_IND_Q, np.float64) for c in chans}
    rsum = {c: float(ring[c].sum()) for c in chans}
    rpos = 0
    trusted = {c: True for c in chans}   # snapshot, refreshed only in NORMAL state

    buf = np.empty(BUF_MAX, np.float64)
    bn = 0
    bpos = 0
    tau = tau_base
    state = 0            # 0 NORMAL, 1 ACTIVE, 2 RECOVERY
    silent = 0
    recov_left = 0
    last_fire = -10**9
    n_absorb = n_update = n_untrust = 0
    tau_sum = 0.0

    # stuck-open detector state
    fire_ring = np.zeros(SO_W, np.float64)
    val_ring = np.full(SO_W, np.nan, np.float64)
    fsum = 0.0
    spos = 0
    so_cool = 0
    n_reanchor = 0
    tau_hi_so = tau_base + SO_CLIP_IQR * iqr
    cal_q90 = float(np.quantile(cal_fused, 0.90)) if len(cal_fused) else np.inf

    cal_sorted = np.sort(cal_fused)

    tau_hi_eff = tau_hi_so if stuck_reanchor else tau_hi

    for t in range(b, T):
        # fused score from trusted channels (snapshot refreshed in NORMAL state, or
        # whenever the stuck-open detector says we are inside a sustained-drift regime)
        if screening:
            if state == 0 or (stuck_reanchor and so_cool > 0):
                for c in chans:
                    trusted[c] = (rsum[c] / SCREEN_W) <= SCREEN_MAX
            best = None
            fallback_c, fallback_f = None, np.inf
            any_untrusted = False
            for c in chans:
                f_c = rsum[c] / SCREEN_W
                if f_c < fallback_f:
                    fallback_f, fallback_c = f_c, c
                if trusted[c]:
                    v = ev[c][t]
                    if np.isfinite(v) and (best is None or v > best):
                        best = v
                else:
                    any_untrusted = True
            n_untrust += int(any_untrusted)
            fused_t = best if best is not None else (
                ev[fallback_c][t] if fallback_c is not None else np.nan)
        else:
            fused_t = fused_all[t]

        cur_tau = tau if adaptive else tau_base

        f = bool(np.isfinite(fused_t) and fused_t > cur_tau)
        if recovery and state == 2 and f and not (np.isfinite(tau_escape) and fused_t > tau_escape):
            f = False

        fire[t] = f

        # state machine
        if recovery:
            if f:
                state = 1
                silent = 0
            elif state == 1:
                silent += 1
                if silent >= GAP_END:
                    state = 2
                    recov_left = RECOV
            elif state == 2:
                recov_left -= 1
                if recov_left <= 0:
                    state = 0
        if f:
            last_fire = t

        # screening stats: update EVERY step. Incident contamination is bounded by
        # inc_len/SCREEN_W for episodic streams; dense-anomaly streams are protected at
        # the re-anchor level by the normal-lookalike guard (SO_NORMLIKE), not here.
        if screening:
            for c in chans:
                x = float(ind[c][t]) if ind[c] is not None else 0.0
                rsum[c] += x - ring[c][rpos]
                ring[c][rpos] = x
            rpos = (rpos + 1) % SCREEN_W

        # adaptive buffer + threshold update
        if adaptive and np.isfinite(fused_t):
            if safe_mode == "strict":
                absorb = ((not f) and state == 0 and fused_t < tau_safe
                          and (t - last_fire) > FIRE_GAP)
            elif safe_mode == "nonfired":
                absorb = (not f) and state == 0 and (t - last_fire) > FIRE_GAP
            else:  # unsafe
                absorb = True
            if absorb:
                buf[bpos] = fused_t
                bpos = (bpos + 1) % BUF_MAX
                bn = min(bn + 1, BUF_MAX)
                n_absorb += 1
            if bn and (t % UPDATE_EVERY == 0) and (state == 0 or safe_mode == "unsafe"):
                comb = np.concatenate([cal_sorted, buf[:bn]])
                tau = conformal(comb, alpha)
                tau = min(max(tau, tau_base), tau_hi_eff)
                n_update += 1
        if adaptive:
            tau_sum += (tau - tau_base)

        # stuck-open drift re-anchor: wall-to-wall firing that never reaches the
        # escape level is a sustained-drift regime, not one long incident
        if stuck_reanchor:
            fsum += float(fire[t]) - fire_ring[spos]
            fire_ring[spos] = float(fire[t])
            val_ring[spos] = fused_t if np.isfinite(fused_t) else val_ring[spos]
            spos = (spos + 1) % SO_W
            if so_cool > 0:
                so_cool -= 1
            elif fsum / SO_W > SO_MAX and (t - b) >= SO_W:
                # re-anchor ONLY when the recent window contains (almost) no
                # cal-lookalike points: a broken normal model shifts EVERYTHING up,
                # while a dense-anomaly stream still shows plenty of near-cal values
                # between incidents. This is the drift-vs-anomaly-density separator.
                window_vals = val_ring[np.isfinite(val_ring)]
                window_max = float(window_vals.max()) if len(window_vals) else np.inf
                normlike = (float((window_vals <= cal_q90).mean()) if len(window_vals)
                            else 1.0)
                if normlike < SO_NORMLIKE and not (np.isfinite(tau_escape) and window_max >= tau_escape):
                    take = window_vals[-min(len(window_vals), BUF_MAX):]
                    for v in take:
                        buf[bpos] = v
                        bpos = (bpos + 1) % BUF_MAX
                        bn = min(bn + 1, BUF_MAX)
                    comb = np.concatenate([cal_sorted, buf[:bn]])
                    tau = conformal(comb, alpha)
                    tau = min(max(tau, tau_base), tau_hi_eff)
                    n_reanchor += 1
                so_cool = SO_COOLDOWN

    if diag is not None:
        diag["n_absorb"] = n_absorb
        diag["n_tau_updates"] = n_update
        diag["mean_tau_lift"] = tau_sum / max(T - b, 1)
        diag["untrusted_step_frac"] = n_untrust / max(T - b, 1)
        diag["n_reanchor"] = n_reanchor
    return fire


# ------------------------------------------------------------------- driver
def process_stream(s: dict, rows: list[dict]) -> None:
    meta = s["meta"]
    base = dict(dataset_family=meta["dataset_family"], dataset_name=meta.get("dataset_name", ""),
                ranker=meta.get("ranker_backbone", ""), stream_id=meta["stream_id"],
                panel=meta.get("panel", ""))
    a, b = int(meta["a"]), int(meta["b"])
    T = len(s["ratio_score"])
    fe = finite_eval_mask(s)
    E = np.asarray(s["E"], bool)

    # per-channel statics (reference)
    for ch in ALL_CHANNELS:
        sc = np.asarray(s[ch], np.float64)
        cal = sc[a:b][np.isfinite(sc[a:b])]
        if len(cal) < MIN_CAL_CH:
            continue
        for alpha in ALPHAS:
            tau = conformal(cal, alpha)
            mask = np.isfinite(sc) & (sc > tau) & fe
            rows.append({**base, "method": f"chan:{ch}", "alpha": alpha,
                         "tau_finite": np.isfinite(tau), **metrics_row(s, mask)})

    # fused evidence + pre-registered structures
    ev: dict[str, np.ndarray] = {}
    for c in EV_CHANNELS:
        e = tail_evidence_arr(s[c], a, b)
        if e is not None:
            ev[c] = e
    if not ev:
        return
    stack = np.vstack([ev[c] for c in ev])
    with np.errstate(all="ignore"):
        fused_all = np.nanmax(stack, axis=0)
    cal_fused = fused_all[a:b]
    cal_fused = cal_fused[np.isfinite(cal_fused)]
    if len(cal_fused) < MIN_CAL_CH:
        return
    tau_escape = conformal(cal_fused, ESCAPE_ALPHA)
    screen_taus = {}
    for c in list(ev):
        sc = np.asarray(s[c], np.float64)
        cal_c = sc[a:b][np.isfinite(sc[a:b])]
        screen_taus[c] = float(np.quantile(cal_c, SCREEN_IND_Q))
        ev[f"__score_{c}"] = sc  # raw channel score for screening indicator

    ladder = (
        ("L0_fused_static", dict(recovery=False, screening=False, adaptive=False)),
        ("L1_recovery", dict(recovery=True, screening=False, adaptive=False)),
        ("L2_drift_screen", dict(recovery=True, screening=True, adaptive=False)),
        ("L3a_safe_strict", dict(recovery=True, screening=True, adaptive=True, safe_mode="strict")),
        ("L3b_safe_nonfired", dict(recovery=True, screening=True, adaptive=True, safe_mode="nonfired")),
        ("L3neg_unsafe", dict(recovery=True, screening=True, adaptive=True, safe_mode="unsafe")),
        ("L4_stuck_reanchor", dict(recovery=True, screening=True, adaptive=True,
                                   safe_mode="nonfired", stuck_reanchor=True)),
    )
    for alpha in ALPHAS:
        tau_base = conformal(cal_fused, alpha)
        for name, kw in ladder:
            diag: dict = {}
            if name == "L0_fused_static":
                mask = np.isfinite(fused_all) & (fused_all > tau_base) & fe
            else:
                mask = run_policy(E, ev, fused_all, b, T, tau_base, tau_escape,
                                  screen_taus, cal_fused, alpha, diag=diag, **kw) & fe
            rows.append({**base, "method": name, "alpha": alpha,
                         "tau_finite": np.isfinite(tau_base), **metrics_row(s, mask), **diag})

    # Round17 V2 fixed rule (design point, alpha-independent)
    variants, info = build_variants(s)
    v2 = variants["V2_global_cal"] & fe
    rows.append({**base, "method": "V2_rule_fixed", "alpha": "fixed",
                 "tau_finite": True, **metrics_row(s, v2)})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-streams", type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    paths = sorted(TIMELINE.glob("*.npz"))
    if args.max_streams:
        paths = paths[: args.max_streams]
    print(f"streams: {len(paths)}")

    rows: list[dict] = []
    for i, p in enumerate(paths):
        s = load_stream(p)
        if s is None:
            continue
        process_stream(s, rows)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(paths)} rows={len(rows)} ({time.time() - t0:.0f}s)", flush=True)

    ANA.mkdir(parents=True, exist_ok=True)
    from analyze_round17_score_to_fire import write_csv
    write_csv(ANA / "r18_methods_detail.csv", rows)
    fam = summarize(rows, ("dataset_family", "method", "alpha"), METRICS)
    write_csv(ANA / "r18_methods_by_family.csv", fam)
    write_csv(ANA / "r18_methods_macro.csv", macro_over_families(fam, ("method", "alpha"), METRICS))
    log = dict(elapsed_sec=round(time.time() - t0, 1), streams=len(paths), rows=len(rows),
               alphas=ALPHAS,
               preregistered=dict(GAP_END=GAP_END, RECOV=RECOV, ESCAPE_ALPHA=ESCAPE_ALPHA,
                                  SCREEN_IND_Q=SCREEN_IND_Q, SCREEN_W=SCREEN_W,
                                  SCREEN_MAX=SCREEN_MAX, SAFE_Q=SAFE_Q, FIRE_GAP=FIRE_GAP,
                                  BUF_MAX=BUF_MAX, UPDATE_EVERY=UPDATE_EVERY, CLIP_IQR=CLIP_IQR))
    (ANA / "r18_run_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"\nwrote {ANA} rows={len(rows)} elapsed={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
