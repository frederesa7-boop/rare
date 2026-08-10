# -*- coding: utf-8 -*-
"""R29 pAUC-EDR@k: red-team-hardened incident diagnosis metric, full field.

Derived from r29_acb.py (any-hit ACB@k).  Three hardening changes
(pre-registered 2026-07-14):

1. FIRST-m VERDICT (replaces any-hit):
     An event is *diagnosed* at operating point alpha, top-k  <=>  among the
     first m=3 fired steps (in time order) INSIDE the event, at least one has
     hit_k(t) True.  m=3 fixed.  Everything else unchanged:
       Event      = maximal contiguous run of the (post-override) E mask
                    restricted to the eval region (t >= b).
       Stream     EDR@k(alpha) = #diagnosed events / #events
                  FPR_N(alpha) = |fired & N| / |N|
       Family     aggregate streams FIRST at each alpha by plain means
       Envelope   right-continuous step g(x) = max{EDR : FPR <= x}
       pAUC-EDR@k(beta) = (1/beta) * int_0^beta g, beta in {0.05, 0.10}
       alpha grid np.geomspace(0.002, 0.30, 24) rounded to 10 digits.

2. CHANCE FLOOR:
     Per stream, per alpha: keep the REAL fire mask, randomly permute the
     hit_k array within the eval region (np.random.default_rng(seed=stream
     ordinal, i.e. running 0-based index of streams that pass the filters,
     in sorted timeline order), 10 repeats, mean), same first-m verdict ->
     EDR_chance.  One shared permutation per repeat across all k (preserves
     hit1 <= hit3 <= hit5 <= hit10 nesting).  Family aggregation + envelope
     integration identical to the real metric -> pAUC-EDR-chance@k(0.05).

3. calls/1k COMPANION:
     At the compliant operating point with the best EDR (max family-mean EDR
     among alphas with family-mean FPR_N <= 0.05; ties broken by fewer
     calls), report mean calls_per_1k = 1000*|fired|/T_eval per stream,
     averaged over streams (T_eval = full eval region, E included).
     NaN if no compliant point exists.

Methods (7): Ours-old-mainline (fire logic copied verbatim from
r29_pointf1.py: router(x22 dyn/con)+F1 confirm+ultra for continuous / plain
a3e conformal+F1 confirm+ultra for micro) + 6 baselines TSAD-TranAD/CATCH/
TFMAE, Domain-BOCPD/MTGFlow/D3R via conformal(trim_cal, alpha).

k in {1, 3, 5, 10}.  Lotka skipped; 11 families.

Writes results/r29_edr_by_family.csv with columns
  dataset_family, method, k, edr_pauc_005, edr_pauc_010, chance_pauc_005,
  best_edr_at_fpr005, calls_per_1k_at_best, n_streams, n_events_total
plus results/r29_edr_points_by_family.csv (family-mean per-alpha points).

Self-check: run with --selfcheck to print, for 2 non-trivial streams,
event count / first-3-fired-step diagnosed count / any-hit diagnosed count /
FPR, plus a pure-python brute-force recount of the first-m verdict, and to
confirm first-m <= any-hit (strictly less on at least one shown stream when
one exists in scan range).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R17 = HERE.parent / "codex_round17_score_to_fire_diagnosis"
R18 = HERE.parent / "codex_round18_online_policies"
R20 = HERE.parent / "codex_round20_envelope_ablation"
TIMELINE = R17 / "results" / "timeline"
ENV = R20 / "results" / "env_scores"
X22 = R20 / "results" / "x22_scores"
OUT = HERE / "results"
for p in (R17, R18, R20, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from analyze_round17_score_to_fire import load_stream, write_csv  # noqa: E402
from analyze_round18_methods import conformal  # noqa: E402
from route_r204 import route_mask  # noqa: E402
import r26_eval as E26  # noqa: E402
from r26_eval import apply_overrides, trim_cal  # noqa: E402

MIN_SEED = 8
M_FIRST = 3          # first-m verdict, fixed
N_REP = 10           # chance-floor permutation repeats
KS = (1, 3, 5, 10)
BETAS = (0.05, 0.10)
FINE = tuple(round(float(x), 10) for x in np.geomspace(0.002, 0.30, 24))
FAMS = ('SWaT', 'MSDS', 'Eadro', 'GAIA', 'Nonlinear', 'RCAEval', 'DejaVu',
        'PetShop', 'Nezha', 'WADI', 'LEMMA')
METHODS = ("Ours-old-mainline", "TSAD-TranAD", "TSAD-CATCH", "TSAD-TFMAE",
           "Domain-BOCPD", "Domain-MTGFlow", "Domain-D3R")


# ------------------------------------------------------------------ envelope
def pauc_step(points, beta):
    """(1/beta) * integral over [0, beta] of the right-continuous step
    envelope g(x) = max{y_i : fpr_i <= x}; 0 if no point lands in [0, beta].
    (Identical construction to r26_pauc.pauc_step / r29_acb.acb_step.)"""
    pts = sorted((float(f), float(a)) for f, a in points
                 if np.isfinite(f) and np.isfinite(a) and f <= beta)
    if not pts:
        return 0.0
    fs, gs = [], []
    for f, a in pts:
        if fs and f == fs[-1]:
            gs[-1] = max(gs[-1], a)
        else:
            fs.append(f)
            gs.append(a)
    for i in range(1, len(gs)):
        gs[i] = max(gs[i], gs[i - 1])
    area = 0.0
    for i, f in enumerate(fs):
        x1 = min(fs[i + 1] if i + 1 < len(fs) else beta, beta)
        if x1 > f:
            area += gs[i] * (x1 - f)
    return area / beta


# ------------------------------------------------------------ event helpers
def event_ids(E):
    """Label maximal contiguous True-runs of E: eid[t] = event index or -1.
    Returns (eid, n_events)."""
    E = np.asarray(E, bool)
    eid = np.full(len(E), -1, np.int64)
    n = 0
    inside = False
    for t, v in enumerate(E):
        if v:
            if not inside:
                inside = True
                n += 1
            eid[t] = n - 1
        else:
            inside = False
    return eid, n


def firstm_frame(fire, E, eid):
    """Per fire mask: (ft, ev, sel) where ft = time-ordered indices of fired
    steps inside events, ev = their event ids, sel = rank-within-event < m.
    Returns None if no fired step lies inside any event."""
    ft = np.flatnonzero(fire & E)
    if ft.size == 0:
        return None
    ev = eid[ft]                       # non-decreasing (ft ascending in time)
    starts = np.flatnonzero(np.r_[True, ev[1:] != ev[:-1]])
    counts = np.diff(np.r_[starts, ev.size])
    ranks = np.arange(ev.size) - np.repeat(starts, counts)
    return ft, ev, ranks < M_FIRST


def diag_count(frame, hit):
    """#events diagnosed under first-m given a (possibly permuted) hit array."""
    if frame is None:
        return 0
    ft, ev, sel = frame
    keep = sel & hit[ft]
    return int(np.unique(ev[keep]).size)


def stream_point(fire, E, N, eid, n_ev, hits, perm_hits, t_eval):
    """Per-stream operating point:
    (fpr_N, calls_per_1k, {k: EDR@k}, {k: EDR_chance@k})."""
    fpr = float((fire & N).sum()) / max(int(N.sum()), 1)
    calls = 1000.0 * float(fire.sum()) / max(t_eval, 1)
    frame = firstm_frame(fire, E, eid)
    edr, cha = {}, {}
    for k in KS:
        edr[k] = (diag_count(frame, hits[k]) / n_ev) if n_ev else 0.0
        if n_ev:
            cha[k] = float(np.mean([diag_count(frame, ph[k])
                                    for ph in perm_hits])) / n_ev
        else:
            cha[k] = 0.0
    return fpr, calls, edr, cha


def make_perm_hits(hits, fe, stream_ord):
    """N_REP permuted copies of the hit arrays: values shuffled within the
    eval region only; one shared permutation per repeat across all k."""
    idx = np.flatnonzero(fe)
    rng = np.random.default_rng(stream_ord)
    out = []
    for _ in range(N_REP):
        p = rng.permutation(idx.size)
        d = {}
        for k in KS:
            h = hits[k].copy()
            h[idx] = hits[k][idx][p]
            d[k] = h
        out.append(d)
    return out


# ---------------------------------------------------------------- fire logic
def oldmain_fires(s0, sid, a, b, T, confirm, fe, alphas):
    """Ours-old-mainline fire masks per alpha; verbatim logic of r29_pointf1."""
    fires = {}
    xp = X22 / f"{sid}__x22_s42.npz"
    ep = ENV / f"{sid}__s42__a3e.npz"
    if xp.exists():
        z = np.load(xp, allow_pickle=True)
        dyn = np.asarray(z["ratio_cell_ME"], np.float64)
        con = np.asarray(z["ratio_cell_L_abs"], np.float64)
        if len(dyn) == T:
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
                cal = sc[a:b][np.isfinite(sc[a:b])]
                if len(cal) >= MIN_SEED:
                    tu = conformal(cal, 0.001)
                    ultra = np.isfinite(sc) & np.isfinite(tu) & (sc > tu)
                    for alpha in alphas:
                        hit = np.isfinite(sc) & (sc > conformal(cal, alpha)) & fe
                        fires[alpha] = (hit & confirm) | (ultra & fe)
    return fires


def load_micro_scores():
    """sid -> {label: (score_te_segment, trimmed_cal_seed)}; from r29_pointf1."""
    micro_scores = {}
    for path in sorted(E26.MICROCAL.glob("micro__*__cal.npz")):
        method = path.stem.split("__")[-2]
        if method not in E26.TSAD + E26.DOM:
            continue
        with np.load(path, allow_pickle=True) as data:
            payload = {k: data[k] for k in data.files}
        seed = trim_cal(payload["score_cal"])
        smap = json.loads(str(payload["stream_map_json"]))
        score = np.asarray(payload["score_te"], np.float64)
        keys = np.asarray(payload["case_keys"], dtype=object)
        offs = np.asarray(payload["case_offsets"], np.int64)
        lens = np.asarray(payload["case_lengths"], np.int64)
        label = f"TSAD-{method}" if method in E26.TSAD else (
            "Domain-BOCPD" if method == "BARO-BOCPD" else f"Domain-{method}")
        for ck, off, ln in zip(keys, offs, lens):
            for sid in smap.get(str(ck), []):
                micro_scores.setdefault(sid, {})[label] = (
                    score[int(off):int(off + ln)], seed)
    return micro_scores


def baseline_channels(meta, sid, T, b, micro_scores):
    """label -> (full-length score with NaN warmup, trimmed cal seed)."""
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
            seed = trim_cal(z9["score_cal"])
            if len(seed) < MIN_SEED:
                continue
            full = np.full(T, np.nan)
            full[b:] = ste
            label = f"TSAD-{method}" if method in E26.TSAD else (
                "Domain-BOCPD" if method == "BARO-BOCPD" else f"Domain-{method}")
            chans[label] = (full, seed)
    elif sid in micro_scores:
        for label, (score, seed) in micro_scores[sid].items():
            if len(score) != T - b or len(seed) < MIN_SEED:
                continue
            full = np.full(T, np.nan)
            full[b:] = score
            chans[label] = (full, seed)
    return chans


# ------------------------------------------------------------------ selfcheck
def brute_force_firstm(fire, E, hit, m):
    """Independent pure-python recount: events / first-m diagnosed / any-hit
    diagnosed."""
    T = len(E)
    events = []
    start = None
    for t in range(T):
        if E[t] and start is None:
            start = t
        elif not E[t] and start is not None:
            events.append((start, t - 1))
            start = None
    if start is not None:
        events.append((start, T - 1))
    diag_m = 0
    diag_any = 0
    for (s_, e_) in events:
        fired_ts = [t for t in range(s_, e_ + 1) if fire[t]]
        if any(hit[t] for t in fired_ts):
            diag_any += 1
        if any(hit[t] for t in fired_ts[:m]):
            diag_m += 1
    return len(events), diag_m, diag_any


def selfcheck_stream(sid, fam, fire_byalpha, E, N, eid, n_ev, hits):
    """Try mid-grid then coarser alphas; return printable record or None."""
    for ai in (12, 16, 20, 23):
        alpha = FINE[ai]
        if alpha not in fire_byalpha:
            continue
        fire = fire_byalpha[alpha]
        frame = firstm_frame(fire, E, eid)
        diag_m = diag_count(frame, hits[3])
        diag_any = int(np.unique(eid[fire & hits[3] & E]).size)
        if diag_any == 0:
            continue
        bf_ev, bf_m, bf_any = brute_force_firstm(fire, E, hits[3], M_FIRST)
        fpr = float((fire & N).sum()) / max(int(N.sum()), 1)
        return dict(sid=sid, fam=fam, alpha=alpha, n_ev=n_ev, diag_m=diag_m,
                    diag_any=diag_any, fpr=fpr, bf_ev=bf_ev, bf_m=bf_m,
                    bf_any=bf_any)
    return None


def run(selfcheck=False):
    t0 = time.time()
    micro_scores = load_micro_scores()
    # acc[(fam, method)][alpha] -> list of (fpr, calls, {k:edr}, {k:chance})
    acc = defaultdict(lambda: defaultdict(list))
    sids_of = defaultdict(set)
    nev_of = defaultdict(int)
    n = 0
    printed = []
    seen_strict = False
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
        hits = {k: np.asarray(s[f"hit{k}"], bool) for k in KS}
        eid, n_ev = event_ids(E)
        if n_ev == 0:
            continue
        stream_ord = n                       # seed = running stream ordinal
        confirm = (np.asarray(s0["raw_confirm"], bool)
                   | np.asarray(s0["head_confirm"], bool)
                   | np.asarray(s0["morph_confirm"], bool))

        per_method = {}
        fires = oldmain_fires(s0, sid, a, b, T, confirm, fe, FINE)
        if fires:
            per_method["Ours-old-mainline"] = fires
        if not selfcheck:
            for label, (full, seed) in baseline_channels(
                    meta, sid, T, b, micro_scores).items():
                per_method[label] = {
                    alpha: np.isfinite(full)
                    & (full > conformal(seed, alpha)) & fe
                    for alpha in FINE}

        if selfcheck:
            if "Ours-old-mainline" in per_method:
                rec = selfcheck_stream(sid, fam,
                                       per_method["Ours-old-mainline"],
                                       E, N, eid, n_ev, hits)
                if rec is not None:
                    strict = rec["diag_m"] < rec["diag_any"]
                    # 2nd slot: prefer a strictly-less stream if none seen yet
                    if len(printed) < 1 or strict or (len(printed) < 2
                                                      and n > 400):
                        if len(printed) < 2:
                            printed.append(rec)
                            seen_strict |= strict
                            print(f"[SELFCHECK] sid={rec['sid']} fam={rec['fam']}"
                                  f" alpha={rec['alpha']:.6g}")
                            print(f"  events={rec['n_ev']}  "
                                  f"diag@3 first-{M_FIRST}={rec['diag_m']}  "
                                  f"diag@3 any-hit={rec['diag_any']}  "
                                  f"FPR_N={rec['fpr']:.6f}")
                            print(f"  brute-force: events={rec['bf_ev']} "
                                  f"first-m={rec['bf_m']} any-hit={rec['bf_any']}")
                            ok = (rec["bf_ev"] == rec["n_ev"]
                                  and rec["bf_m"] == rec["diag_m"]
                                  and rec["bf_any"] == rec["diag_any"]
                                  and rec["diag_m"] <= rec["diag_any"])
                            print(f"  MATCH={ok}  first-m<=any-hit="
                                  f"{rec['diag_m'] <= rec['diag_any']}  "
                                  f"strictly-less={strict}")
                            if not ok:
                                raise SystemExit("[SELFCHECK] mismatch, abort")
                if len(printed) == 2:
                    print(f"\n[SELFCHECK] 2/2 streams verified; first-m is "
                          f"never looser than any-hit"
                          + (", strictly stricter on >=1 stream shown"
                             if seen_strict else
                             " (no strictly-less stream in scan range)"),
                          flush=True)
                    return
            n += 1
            continue

        perm_hits = make_perm_hits(hits, fe, stream_ord) if per_method else []
        t_eval = int(fe.sum())
        for method, byalpha in per_method.items():
            if sid not in sids_of[(fam, method)]:
                sids_of[(fam, method)].add(sid)
                nev_of[(fam, method)] += n_ev
            for alpha, fire in byalpha.items():
                acc[(fam, method)][alpha].append(
                    stream_point(fire, E, N, eid, n_ev, hits, perm_hits,
                                 t_eval))
        n += 1
        if n % 300 == 0:
            print(f"[edr] {n} sids {time.time() - t0:.0f}s", flush=True)

    if selfcheck:
        print(f"[SELFCHECK] scanned all streams, printed={len(printed)}")
        return

    # ---- family aggregation: mean over streams at each alpha, then envelope
    pt_rows = []
    out_rows = []
    for (fam, method), byalpha in sorted(acc.items()):
        pts = {k: [] for k in KS}          # (fpr_mean, edr_mean)
        cpts = {k: [] for k in KS}         # (fpr_mean, chance_mean)
        opts = []                          # (fpr_mean, calls_mean, {k: edr})
        for alpha in sorted(byalpha):
            lst = byalpha[alpha]
            fpr_mean = float(np.mean([f for f, _, _, _ in lst]))
            calls_mean = float(np.mean([c for _, c, _, _ in lst]))
            row = dict(dataset_family=fam, method=method, alpha=alpha,
                       fpr_N_mean=fpr_mean, calls_per_1k_mean=calls_mean,
                       n_streams=len(lst))
            edr_means = {}
            for k in KS:
                edr_mean = float(np.mean([e[k] for _, _, e, _ in lst]))
                cha_mean = float(np.mean([c[k] for _, _, _, c in lst]))
                row[f"edr_at_{k}_mean"] = edr_mean
                row[f"chance_at_{k}_mean"] = cha_mean
                pts[k].append((fpr_mean, edr_mean))
                cpts[k].append((fpr_mean, cha_mean))
                edr_means[k] = edr_mean
            opts.append((fpr_mean, calls_mean, edr_means))
            pt_rows.append(row)
        n_streams = len(sids_of[(fam, method)])
        for k in KS:
            compliant = [(e[k], c) for f, c, e in opts if f <= 0.05]
            if compliant:
                best_edr = max(e for e, _ in compliant)
                best_calls = min(c for e, c in compliant if e == best_edr)
            else:
                best_edr, best_calls = 0.0, float("nan")
            out_rows.append(dict(
                dataset_family=fam, method=method, k=k,
                edr_pauc_005=pauc_step(pts[k], 0.05),
                edr_pauc_010=pauc_step(pts[k], 0.10),
                chance_pauc_005=pauc_step(cpts[k], 0.05),
                best_edr_at_fpr005=best_edr,
                calls_per_1k_at_best=best_calls,
                n_streams=n_streams,
                n_events_total=nev_of[(fam, method)]))

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "r29_edr_points_by_family.csv", pt_rows)
    write_csv(OUT / "r29_edr_by_family.csv", out_rows)

    # ---- console: k=3 family x method pAUC-EDR@0.05 (chance) + macro means
    tab = {(r["dataset_family"], r["method"], r["k"]): r for r in out_rows}
    print(f"\n== pAUC-EDR@0.05, k=3, first-m={M_FIRST} "
          f"(family x method; cell = edr (chance), ~ if edr<=2*chance) ==")
    print("family," + ",".join(METHODS))
    for fam in FAMS:
        cells = []
        for m in METHODS:
            r = tab.get((fam, m, 3))
            if r is None:
                cells.append("-")
            else:
                flag = "~" if r["edr_pauc_005"] <= 2 * r["chance_pauc_005"] \
                    else ""
                cells.append(f"{r['edr_pauc_005']:.4f}"
                             f"({r['chance_pauc_005']:.4f}){flag}")
        print(f"{fam}," + ",".join(cells))
    print("\n== events per family (n_events_total / n_streams, by method) ==")
    print("family," + ",".join(METHODS))
    for fam in FAMS:
        cells = []
        for m in METHODS:
            r = tab.get((fam, m, 3))
            cells.append(f"{r['n_events_total']}/{r['n_streams']}"
                         if r else "-")
        print(f"{fam}," + ",".join(cells))
    print("\n== macro over families: pAUC-EDR@0.05 by k (chance in parens) ==")
    print("method," + ",".join(f"k={k}" for k in KS) + ",n_fams")
    for m in METHODS:
        vals = []
        for k in KS:
            rs = [tab[(fam, m, k)] for fam in FAMS if (fam, m, k) in tab]
            if rs:
                vals.append(f"{float(np.mean([r['edr_pauc_005'] for r in rs])):.4f}"
                            f"({float(np.mean([r['chance_pauc_005'] for r in rs])):.4f})")
            else:
                vals.append("nan")
        nf = sum((fam, m, 3) in tab for fam in FAMS)
        print(f"{m}," + ",".join(vals) + f",{nf}")
    print("\n== k=3 best EDR@FPR<=0.05 + calls/1k at that point ==")
    print("family," + ",".join(METHODS))
    for fam in FAMS:
        cells = []
        for m in METHODS:
            r = tab.get((fam, m, 3))
            if r is None:
                cells.append("-")
            else:
                c = r["calls_per_1k_at_best"]
                cs = f"{c:.1f}" if np.isfinite(c) else "nan"
                cells.append(f"{r['best_edr_at_fpr005']:.3f}@{cs}")
        print(f"{fam}," + ",".join(cells))
    print(f"\n[EDR-DONE] sids={n} elapsed={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    run(selfcheck=args.selfcheck)
