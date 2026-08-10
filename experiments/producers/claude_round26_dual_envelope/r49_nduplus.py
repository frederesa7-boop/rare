# -*- coding: utf-8 -*-
"""R49: silence-inclusive NDU+ as the primary metric + trim-convention
sensitivity.  Lite PACE + 4 audited baselines, k=3, curated panel.  Both
calibration conventions (trimmed / untrimmed) applied to EVERY gate;
NDU+ = per-family max(NDU, 0); NDU+ bootstrap under the trimmed convention.
"""
from __future__ import annotations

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
for p in (R17, R18, R20, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from analyze_round17_score_to_fire import load_stream  # noqa: E402
from analyze_round18_methods import conformal  # noqa: E402
import r26_eval as E26  # noqa: E402
from r26_eval import apply_overrides, trim_cal  # noqa: E402
from r29_edr import FINE, MIN_SEED  # noqa: E402
from r34_unified_full import nan_trim  # noqa: E402
from r46_internal_deploy_ablation import load_a3e_raw  # noqa: E402

FAMS = ('SWaT', 'Eadro', 'GAIA', 'RCAEval', 'DejaVu', 'PetShop', 'Nezha',
        'WADI', 'LEMMA')
METHODS = ("PACE", "TSAD-TranAD", "Domain-BOCPD", "Domain-MTGFlow",
           "Domain-D3R")
LAMBDAS = tuple(round(float(x), 6) for x in np.linspace(0, 2, 41))
SLICES = (0.0, 0.2, 0.35, 0.5, 1.0, 2.0)
NA = len(FINE)


def micro_scores_conv(trim):
    out = {}
    for path in sorted(E26.MICROCAL.glob("micro__*__cal.npz")):
        method = path.stem.split("__")[-2]
        if method not in E26.TSAD + E26.DOM:
            continue
        z = np.load(path, allow_pickle=True)
        pool = np.asarray(z["score_cal"], np.float64)
        pool = pool[np.isfinite(pool)]
        seed = trim_cal(pool) if trim else pool
        smap = json.loads(str(z["stream_map_json"]))
        score = np.asarray(z["score_te"], np.float64)
        keys = np.asarray(z["case_keys"], dtype=object)
        offs = np.asarray(z["case_offsets"], np.int64)
        lens = np.asarray(z["case_lengths"], np.int64)
        label = (f"TSAD-{method}" if method in E26.TSAD else
                 ("Domain-BOCPD" if method == "BARO-BOCPD"
                  else f"Domain-{method}"))
        if label not in METHODS:
            continue
        for ck, off, ln in zip(keys, offs, lens):
            for sid in smap.get(str(ck), []):
                out.setdefault(sid, {})[label] = (
                    score[int(off):int(off + ln)], seed)
    return out


def chans_for(meta, sid, T, b, ms, trim):
    out = {}
    if meta.get("panel") == "continuous":
        ds = str(meta.get("dataset_name", "")).lower()
        for method in E26.TSAD + E26.DOM:
            label = (f"TSAD-{method}" if method in E26.TSAD else
                     ("Domain-BOCPD" if method == "BARO-BOCPD"
                      else f"Domain-{method}"))
            if label not in METHODS:
                continue
            f9 = E26.R9CAL / f"{ds}__{method}__cal.npz"
            if not f9.exists():
                continue
            z9 = np.load(f9, allow_pickle=True)
            ste = np.asarray(z9["score_te"], np.float64)
            if len(ste) != T - b:
                continue
            pool = np.asarray(z9["score_cal"], np.float64)
            pool = pool[np.isfinite(pool)]
            seed = trim_cal(pool) if trim else pool
            if len(seed) < MIN_SEED:
                continue
            full = np.full(T, np.nan)
            full[b:] = ste
            out[label] = (full, seed)
    elif sid in ms:
        for label, (score, seed) in ms[sid].items():
            if len(score) != T - b or len(seed) < MIN_SEED:
                continue
            full = np.full(T, np.nan)
            full[b:] = score
            out[label] = (full, seed)
    return out


def run():
    t0 = time.time()
    MS = {True: micro_scores_conv(True), False: micro_scores_conv(False)}
    pts = defaultdict(list)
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
        fe = np.arange(T) >= b
        E = np.asarray(s["E"], bool) & fe
        N = np.asarray(s["N"], bool) & fe
        if E.sum() == 0 or N.sum() == 0:
            continue
        h3 = np.asarray(s["hit3"], bool)
        nE, nN = max(int(E.sum()), 1), max(int(N.sum()), 1)
        a3e0 = load_a3e_raw(sid, T)
        for trim in (True, False):
            if a3e0 is not None:
                sc = nan_trim(a3e0, a, b) if trim else a3e0
                cal = sc[a:b][np.isfinite(sc[a:b])]
                if len(cal) >= MIN_SEED:
                    fin = np.isfinite(sc)
                    jr = np.empty(NA)
                    fr = np.empty(NA)
                    for i, al in enumerate(FINE):
                        fire = fin & (sc > conformal(cal, al)) & fe
                        jr[i] = float((fire & E & h3).sum()) / nE
                        fr[i] = float((fire & N).sum()) / nN
                    pts[(trim, fam, "PACE")].append((jr, fr))
            for label, (full, seed) in chans_for(meta, sid, T, b,
                                                 MS[trim], trim).items():
                fin = np.isfinite(full)
                jr = np.empty(NA)
                fr = np.empty(NA)
                for i, al in enumerate(FINE):
                    fire = fin & (full > conformal(seed, al)) & fe
                    jr[i] = float((fire & E & h3).sum()) / nE
                    fr[i] = float((fire & N).sum()) / nN
                pts[(trim, fam, label)].append((jr, fr))
        n += 1
        if n % 300 == 0:
            print(f"[r49] {n} {time.time() - t0:.0f}s", flush=True)

    mats = {k: (np.stack([x[0] for x in v]), np.stack([x[1] for x in v]))
            for k, v in pts.items()}

    def ndu(trim, fam, m, lam):
        k = (trim, fam, m)
        if k not in mats:
            return None
        J, F = mats[k]
        jm, fm = J.mean(0), F.mean(0)
        return float(np.max(jm - lam * fm))

    def plus_macro(trim, m, lam):
        vals = [max(ndu(trim, f, m, lam), 0.0) for f in FAMS
                if (trim, f, m) in mats]
        return float(np.mean(vals)) if vals else None

    print("\n== NDU+ (silence-inclusive PRIMARY), trimmed ==")
    print("method," + ",".join(f"lam={x}" for x in SLICES))
    for m in METHODS:
        print(m + "," + ",".join(f"{plus_macro(True, m, x):.4f}"
                                 for x in SLICES))
    first = stable = None
    for lam in LAMBDAS:
        lead = plus_macro(True, "PACE", lam) > max(
            plus_macro(True, m, lam) for m in METHODS[1:])
        if lead and first is None:
            first = lam
        stable = lam if (lead and stable is None) else (
            stable if lead else None)
    print(f"NDU+ crossover: first={first} stable={stable}")
    for lam in (0.35, 0.5, 1.0, 2.0):
        ru = max(plus_macro(True, m, lam) for m in METHODS[1:])
        pv = plus_macro(True, "PACE", lam)
        print(f"  lam={lam}: PACE={pv:.4f} margin={pv - ru:+.4f}")

    print("\n== per-family NDU+ (trimmed): PACE win counts ==")
    for lam in (0.5, 1.0, 2.0):
        wins = 0
        for f in FAMS:
            vals = {m: max(ndu(True, f, m, lam), 0.0) for m in METHODS}
            if max(vals, key=lambda m: vals[m]) == "PACE":
                wins += 1
        print(f"  lam={lam}: {wins}/9")
    print("\n== per-family NDU+ table (lam=0.5 / 1.0) ==")
    for f in FAMS:
        c5 = ",".join(f"{max(ndu(True, f, m, 0.5), 0.0):.3f}"
                      for m in METHODS)
        c1 = ",".join(f"{max(ndu(True, f, m, 1.0), 0.0):.3f}"
                      for m in METHODS)
        print(f"{f},{c5},{c1}")

    print("\n== trimmed vs untrimmed (NDU+ macro deltas) ==")
    for m in METHODS:
        ds = [abs(plus_macro(True, m, x) - plus_macro(False, m, x))
              for x in SLICES]
        print(f"  {m}: max|delta| = {max(ds):.4f}")
    ok = all(plus_macro(False, "PACE", lam) > max(
        plus_macro(False, m, lam) for m in METHODS[1:])
        for lam in (0.5, 1.0, 2.0))
    print(f"  untrimmed: PACE still leads at 0.5/1/2: {ok}")

    print("\n== NDU+ bootstrap (trimmed, B=1000) ==")
    rng = np.random.default_rng(0)
    B = 1000
    sl = (0.35, 0.45, 0.5, 1.0, 2.0)
    mac = {m: {l: np.empty(B) for l in sl} for m in METHODS}
    for bi in range(B):
        for m in METHODS:
            fv = {l: [] for l in sl}
            for f in FAMS:
                k = (True, f, m)
                if k not in mats:
                    continue
                J, F = mats[k]
                idx = rng.integers(0, len(J), len(J))
                jm, fm = J[idx].mean(0), F[idx].mean(0)
                for l in sl:
                    fv[l].append(max(float(np.max(jm - l * fm)), 0.0))
            for l in sl:
                mac[m][l][bi] = float(np.mean(fv[l]))
    for l in sl:
        margin = mac["PACE"][l] - np.max(
            np.stack([mac[m][l] for m in METHODS[1:]]), 0)
        lo, hi = np.percentile(margin, [2.5, 97.5])
        print(f"  lam={l}: margin CI [{lo:+.4f},{hi:+.4f}] "
              f"P(rank1)={float(np.mean(margin > 0)):.3f}")

    print(f"\n[R49-DONE] sids={n} {time.time() - t0:.0f}s")


if __name__ == "__main__":
    run()
