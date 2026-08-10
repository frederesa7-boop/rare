# -*- coding: utf-8 -*-
"""R26 unified evaluation under v2 labels + eval-masks + self-cleaned calibration.

One grading rig for everyone:
  Ours-R26        (main>tau_m(a/2)) | (aux>tau_x(a/2)) -> & confirm | ultra(fixed)
  Ours-R26-noaux  main-only at full alpha, & confirm | ultra
  Ours-R26-bare   main>tau(alpha)                       [diagnostic]
  Ours-old-a3e    old residual envelope, bare           [under new labels]
  Ours-old-F1     old F1 rule as shipped                [under new labels]
  TSAD-TranAD/CATCH/TFMAE, Domain-BOCPD/MTGFlow/D3R     fixed conformal, cal
                  scores robust-trimmed (boss: ALL calibration segments cleaned)
Labels: GAIA -> tz-corrected v2 (per-ranker frozen, hits recomputed, prefix-padded,
cal region excluded from N); eadro/msds -> evalmask excluded points neither E nor N.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PACE_REPO_ROOT", HERE.parents[2]))
R17 = HERE.parent / "codex_round17_score_to_fire_diagnosis"
R18 = HERE.parent / "codex_round18_online_policies"
R20 = HERE.parent / "codex_round20_envelope_ablation"
TIMELINE = R17 / "results" / "timeline"
ENV = R20 / "results" / "env_scores"
SC26 = HERE / "results" / "scores"
R9CAL = HERE.parent / "claude_round9_ad_true_native_threshold_result" / "results" / "cal_npz"
MICROCAL = HERE.parent / "claude_round22_ad_cal_replay" / "results" / "micro_cal_npz"
V2 = Path(
    os.environ.get(
        "PACE_LABEL_FIX_ROOT",
        ROOT / "data" / "frozen_labelfix_v2",
    )
)
OUT = HERE / "results"
for p in (R17, R18, ROOT / "experiments" / "online_gate_deployment"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from analyze_round17_score_to_fire import load_stream, summarize, write_csv  # noqa: E402
from analyze_round18_methods import ALPHAS, METRICS, conformal, metrics_row  # noqa: E402
from online_protocol import hit_mask  # noqa: E402

TSAD = ("TranAD", "CATCH", "TFMAE")
DOM = ("BARO-BOCPD", "MTGFlow", "D3R")
MIN_SEED = 8


def trim_cal(v):
    """Robust self-clean of a calibration score sample: drop > med + 8*IQR."""
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    if len(v) < MIN_SEED:
        return v
    med = np.median(v)
    q75, q25 = np.percentile(v, [75, 25])
    iqr = max(q75 - q25, 1e-9)
    return v[v <= med + 8 * iqr]


# ---------------- label overrides
_gaia_v2 = {}


def gaia_labels(ranker, T):
    if ranker not in _gaia_v2:
        z = np.load(V2 / f"gaia__{ranker}__s0.npz", allow_pickle=True)
        E2 = z["E"].astype(bool)
        rl2 = z["rl"].astype(bool)
        rca = np.asarray(z["rca"], np.float64)
        cal = np.asarray(z["cal_idx"], np.int64)
        N2 = ~E2
        N2[cal] = False
        valid = np.ones(len(E2), bool)
        hits = {k: np.asarray(hit_mask(rca, rl2, valid, k), bool)
                for k in (1, 3, 5, 10)}
        _gaia_v2[ranker] = (E2, N2, hits)
    E2, N2, hits = _gaia_v2[ranker]
    m = T - len(E2)
    if m < 0:
        return None
    pad = lambda x: np.concatenate([np.zeros(m, bool), x])  # noqa: E731
    return dict(E=pad(E2), N=pad(N2),
                **{f"hit{k}": pad(hits[k]) for k in (1, 3, 5, 10)})


_masks = {}


def apply_overrides(s):
    m = s["meta"]
    ds = str(m.get("dataset_name", "")).lower()
    T = len(s["ratio_score"])
    if ds == "gaia":
        ov = gaia_labels(m.get("ranker_backbone", "baro"), T)
        if ov:
            s = dict(s)
            s.update(ov)
            if "gaia" not in _masks:
                p = V2 / "gaia_evalmask_v2.npz"
                _masks["gaia"] = (np.load(p)["excluded"].astype(bool)
                                  if p.exists() else None)
            excl = _masks["gaia"]
            if excl is not None and T >= len(excl):
                pad = np.concatenate([np.zeros(T - len(excl), bool), excl])
                s["N"] = np.asarray(s["N"], bool) & ~pad
    elif ds in ("eadro", "msds"):
        if ds not in _masks:
            p = V2 / f"{ds}_evalmask_v2.npz"
            _masks[ds] = np.load(p)["excluded"].astype(bool) if p.exists() else None
        excl = _masks[ds]
        if excl is not None and len(excl) == T:
            s = dict(s)
            s["N"] = np.asarray(s["N"], bool) & ~excl
    return s


def key_of(meta):
    if meta.get("panel") == "continuous":
        return str(meta.get("dataset_name", "")).lower()
    parts = meta["stream_id"].split("__")     # case_stream, ds, rk, s0, case.., inst
    return f"{meta['dataset_name']}__{'__'.join(parts[4:])}"


def eval_mask(sc, b, tau):
    return np.isfinite(sc) & (sc > tau) & (np.arange(len(sc)) >= b)


def main():
    t0 = time.time()
    rows = []
    micro_base = {}                           # sid -> list of (label, fire-by-alpha)

    # ---- pre-index micro baseline shards: sid -> {label: (full_score, cal_seed)}
    micro_scores = {}
    for path in sorted(MICROCAL.glob("micro__*__cal.npz")):
        parts = path.stem.split("__")
        method = parts[-2]
        if method not in TSAD + DOM:
            continue
        with np.load(path, allow_pickle=True) as data:
            payload = {k: data[k] for k in data.files}
        seed = trim_cal(payload["score_cal"])
        smap = json.loads(str(payload["stream_map_json"]))
        score = np.asarray(payload["score_te"], np.float64)
        keys = np.asarray(payload["case_keys"], dtype=object)
        offs = np.asarray(payload["case_offsets"], np.int64)
        lens = np.asarray(payload["case_lengths"], np.int64)
        label = f"TSAD-{method}" if method in TSAD else (
            "Domain-BOCPD" if method == "BARO-BOCPD" else f"Domain-{method}")
        for ck, off, ln in zip(keys, offs, lens):
            for sid in smap.get(str(ck), []):
                micro_scores.setdefault(sid, {})[label] = (
                    score[int(off):int(off + ln)], seed)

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
        base = dict(dataset_family=fam, dataset_name=meta.get("dataset_name", ""),
                    stream_id=sid)
        confirm = (np.asarray(s0["raw_confirm"], bool)
                   | np.asarray(s0["head_confirm"], bool)
                   | np.asarray(s0["morph_confirm"], bool))

        # ---- old a3e scores (residual learned envelope), reused as the second
        # learned branch of Ours-R26-dual and for the old-method rows
        a3e_sc, a3e_cal = None, None
        ep = ENV / f"{sid}__s42__a3e.npz"
        if ep.exists():
            z = np.load(ep, allow_pickle=True)
            if "ratio_a3e" in z.files:
                sc = np.asarray(z["ratio_a3e"], np.float64)
                if len(sc) == T:
                    cal_o = trim_cal(sc[a:b])
                    if len(cal_o) >= MIN_SEED:
                        a3e_sc, a3e_cal = sc, cal_o

        # ---- Ours-R26
        kp = SC26 / f"{key_of(meta)}.npz"
        if kp.exists():
            z = np.load(kp, allow_pickle=True)
            main_s = np.asarray(z["main"], np.float64)
            aux_s = np.asarray(z["aux"], np.float64)
            cal_ok = z["cal_ok"].astype(bool)
            if len(main_s) == T:
                calm = trim_cal(main_s[cal_ok])
                cala = trim_cal(aux_s[cal_ok])
                if len(calm) < MIN_SEED:          # fallback: trim does the cleaning
                    calm = trim_cal(main_s[a:b])
                if len(cala) < MIN_SEED:
                    cala = trim_cal(aux_s[a:b])
                if len(calm) >= MIN_SEED:
                    a_u = max(0.001, 2.0 / (len(calm) + 1.0))
                    tau_u = conformal(calm, a_u)
                    ultra = eval_mask(main_s, b, tau_u)
                    for alpha in ALPHAS:
                        cand = eval_mask(main_s, b, conformal(calm, alpha / 2))
                        if len(cala) >= MIN_SEED:
                            cand |= eval_mask(aux_s, b, conformal(cala, alpha / 2))
                        rows.append({**base, "method": "Ours-R26", "alpha": alpha,
                                     **metrics_row(s, (cand & confirm) | ultra)})
                        c2 = eval_mask(main_s, b, conformal(calm, alpha))
                        rows.append({**base, "method": "Ours-R26-noaux", "alpha": alpha,
                                     **metrics_row(s, (c2 & confirm) | ultra)})
                        rows.append({**base, "method": "Ours-R26-bare", "alpha": alpha,
                                     **metrics_row(s, c2)})
                        # DUAL learned branches: raw envelope OR old residual
                        # envelope, alpha/2 each (total normal budget <= alpha)
                        if a3e_sc is not None:
                            cd = (eval_mask(main_s, b, conformal(calm, alpha / 2))
                                  | eval_mask(a3e_sc, b, conformal(a3e_cal, alpha / 2)))
                            rows.append({**base, "method": "Ours-R26-dual",
                                         "alpha": alpha,
                                         **metrics_row(s, (cd & confirm) | ultra)})

        # ---- Ours-old (a3e + F1) under new labels
        ep = ENV / f"{sid}__s42__a3e.npz"
        if ep.exists():
            z = np.load(ep, allow_pickle=True)
            if "ratio_a3e" in z.files:
                sc = np.asarray(z["ratio_a3e"], np.float64)
                if len(sc) == T:
                    cal = sc[a:b][np.isfinite(sc[a:b])]
                    if len(cal) >= MIN_SEED:
                        tu = conformal(cal, 0.001)
                        old_ultra = (np.isfinite(sc) & np.isfinite(tu) & (sc > tu)
                                     & (np.arange(T) >= b))
                        for alpha in ALPHAS:
                            hit = eval_mask(sc, b, conformal(cal, alpha))
                            rows.append({**base, "method": "Ours-old-a3e",
                                         "alpha": alpha, **metrics_row(s, hit)})
                            rows.append({**base, "method": "Ours-old-F1",
                                         "alpha": alpha,
                                         **metrics_row(s, (hit & confirm) | old_ultra)})

        # ---- baselines
        if meta.get("panel") == "continuous":
            ds = str(meta.get("dataset_name", "")).lower()
            for method in TSAD + DOM:
                f9 = R9CAL / f"{ds}__{method}__cal.npz"
                if not f9.exists():
                    continue
                z = np.load(f9, allow_pickle=True)
                ste = np.asarray(z["score_te"], np.float64)
                if len(ste) != T - b:
                    continue
                full = np.full(T, np.nan)
                full[b:] = ste
                seed = trim_cal(z["score_cal"])
                if len(seed) < MIN_SEED:
                    continue
                label = f"TSAD-{method}" if method in TSAD else (
                    "Domain-BOCPD" if method == "BARO-BOCPD" else f"Domain-{method}")
                for alpha in ALPHAS:
                    rows.append({**base, "method": label, "alpha": alpha,
                                 **metrics_row(s, eval_mask(full, b, conformal(seed, alpha)))})
        elif sid in micro_scores:
            for label, (score, seed) in micro_scores[sid].items():
                if len(score) != T - b or len(seed) < MIN_SEED:
                    continue
                full = np.full(T, np.nan)
                full[b:] = score
                for alpha in ALPHAS:
                    rows.append({**base, "method": label, "alpha": alpha,
                                 **metrics_row(s, eval_mask(full, b, conformal(seed, alpha)))})
        n += 1
        if n % 200 == 0:
            print(f"[eval] {n} sids, rows={len(rows)}, {time.time() - t0:.0f}s",
                  flush=True)

    write_csv(OUT / "r26_eval_detail.csv", rows)
    write_csv(OUT / "r26_eval_by_family.csv",
              summarize(rows, ("dataset_family", "method", "alpha"), METRICS))
    print(f"[EVAL-DONE] sids={n} rows={len(rows)} elapsed={time.time() - t0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
