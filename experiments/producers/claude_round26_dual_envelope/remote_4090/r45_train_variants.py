# -*- coding: utf-8 -*-
"""R45: STANDALONE A3-E retrain/score driver for the T2 campaigns.

Self-contained: needs only numpy, torch, a3e_envelope.py (same folder), and a
contexts store produced by r44_dump_contexts.py.  Runs identically on the
local 3060 and a rented GPU box.

Modes (combinable):
  --variant full    train the production a3e variant; with --drops also export
                    inference-level expert interventions (drop regime / drop
                    trend, gates recomputed on the zeroed expert)
  --variant local   train the local-only model (no memory/trend experts)
  --contam P        before building training samples, contaminate the fit
                    prefix: random segments totalling fraction P of usable fit
                    steps get fault-like residual bumps y += U(2,5) (log-ratio
                    space, i.e. 7-150x ratio spikes; segment lengths 3-30)

Output per stream: <out>/<sid>__r45.npz with ratio_<tag> arrays where tag in
{a3e, dropmem, droptrend, local}, plus meta stats (cal coverage, gate means).
Training protocol identical to run_round20_a3e: HIDDEN=64, LR=1e-3, seed 42,
FIXED_EPOCHS from a3e_envelope, anchors/tokens causal, top-q mean score.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import sys
HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "codex_round20_envelope_ablation"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from a3e_envelope import (  # noqa: E402
    A3EModel, RECENT, STRIDE, build_anchor, build_tokens, _standardize,
)

HIDDEN = 64
LR = 1e-3
PRED_CHUNK = 2048
MIN_FIT_T = 32
TOPQ = 0.75          # ng.TOPQ (production top-quantile mean over channels)


def topq_mean(excess, q=TOPQ):
    """Production score: mean of the top-(1-q) channel excesses per step."""
    T, d = excess.shape
    k = max(int(round((1.0 - q) * d)), 1)
    out = np.full(T, np.nan, np.float64)
    fin = np.isfinite(excess)
    for t in range(T):
        v = excess[t][fin[t]]
        if len(v):
            kk = min(k, len(v))
            out[t] = float(np.mean(np.sort(v)[-kk:]))
    return out


def build_samples(y, ts, horizon_lim):
    d = y.shape[1]
    wins = sliding_window_view(y, RECENT, axis=0)
    anchors = {}
    RZ, TOK, U, U4, U16 = [], [], [], [], []
    for t in ts:
        ap = (t // 16) * 16
        if ap not in anchors:
            anchors[ap] = (build_anchor(y, ap), build_tokens(y, ap))
        (m, s), tok = anchors[ap]
        rz, tokz = _standardize(wins[t - RECENT].copy(), tok, m, s)
        u = (y[t] - m) / s
        u4 = (y[t + 3] - m) / s if t + 3 < horizon_lim else np.full(d, np.nan)
        u16 = (y[t + 15] - m) / s if t + 15 < horizon_lim else \
            np.full(d, np.nan)
        keep = np.isfinite(u)
        if not keep.any():
            continue
        RZ.append(rz[keep])
        TOK.append(tokz[:, keep].transpose(1, 0, 2))
        U.append(u[keep])
        U4.append(np.where(keep, u4, np.nan)[keep])
        U16.append(np.where(keep, u16, np.nan)[keep])
    if not RZ:
        return None
    return (np.concatenate(RZ).astype(np.float32),
            np.concatenate(TOK).astype(np.float32),
            np.concatenate(U).astype(np.float32),
            np.concatenate(U4).astype(np.float32),
            np.concatenate(U16).astype(np.float32))


def predict_full(model, y, T, drop_expert=None):
    d = y.shape[1]
    wins = sliding_window_view(y, RECENT, axis=0)
    pred = np.full((T, d), np.nan, np.float64)
    anchors = {}
    for c0 in range(RECENT, T, PRED_CHUNK):
        c1 = min(c0 + PRED_CHUNK, T)
        RZ, TOK, MS, POSV = [], [], [], []
        for t in range(c0, c1):
            ap = max((t // STRIDE) * STRIDE, RECENT)
            if ap not in anchors:
                anchors[ap] = (build_anchor(y, ap), build_tokens(y, ap))
            (m, s), tok = anchors[ap]
            rz, tokz = _standardize(wins[t - RECENT].copy(), tok, m, s)
            RZ.append(rz)
            TOK.append(tokz.transpose(1, 0, 2))
            MS.append((m, s))
            POSV.append(t)
        RZa = np.concatenate(RZ).astype(np.float32)
        TOKa = np.concatenate(TOK).astype(np.float32)
        u = model.predict_u(RZa, TOKa, drop_expert=drop_expert)
        u = u.reshape(len(POSV), d)
        for i, t in enumerate(POSV):
            m, s = MS[i]
            pred[t] = m + s * u[i]
    return pred


def contaminate(y, ts, frac, rng):
    """Inject fault-like bumps into fraction `frac` of usable fit steps."""
    y = y.copy()
    n_target = int(round(frac * len(ts)))
    hit = 0
    ts_set = set(int(t) for t in ts)
    while hit < n_target:
        seg = int(rng.integers(3, 31))
        t0 = int(rng.choice(ts))
        amp = float(rng.uniform(2.0, 5.0))
        for t in range(t0, min(t0 + seg, max(ts_set) + 1)):
            if t in ts_set:
                y[t] += amp
                hit += 1
                if hit >= n_target:
                    break
    return y


def run_stream(path, args, out_dir):
    z = np.load(path, allow_pickle=True)
    meta = json.loads(str(z["meta_json"]))
    sid = meta["stream_id"]
    op = out_dir / f"{sid}__r45.npz"
    if op.exists() and not args.overwrite:
        return "skip"
    t0 = time.time()
    y = np.asarray(z["y"], np.float64)
    a, b, T = int(z["a"]), int(z["b"]), int(z["T"])
    fit_rows = np.asarray(z["fit_rows"], bool)
    ts = np.where(fit_rows & (np.arange(T) < a))[0]
    ts = ts[ts >= RECENT + 8]
    if len(ts) < MIN_FIT_T:
        return "thin"
    rng = np.random.default_rng(args.seed + 1000)
    y_tr = contaminate(y, ts, args.contam, rng) if args.contam > 0 else y
    built = build_samples(y_tr, ts, horizon_lim=a)
    if built is None:
        return "nosamples"
    RZ, TOK, U, U4, U16 = built

    arrays, stat = {}, {}
    if args.variant == "full":
        mv = A3EModel(HIDDEN, args.seed, LR, "a3e")
        loss = mv.fit(RZ, TOK, U, U4, U16)
        tags = [("a3e", None)]
        if args.drops:
            tags += [("dropmem", "regime"), ("droptrend", "trend")]
        for tag, drop in tags:
            pred = predict_full(mv, y_tr if args.contam > 0 else y, T,
                                drop_expert=drop)
            excess = y - pred
            arrays[f"ratio_{tag}"] = topq_mean(excess).astype(np.float32)
            stat[tag] = dict(
                cal_cov=float(np.nanmean((excess[a:b] <= 0).astype(float))))
        stat["fit_loss"] = float(loss)
    else:
        mv = A3EModel(HIDDEN, args.seed, LR, "a3e", mode="local")
        loss = mv.fit(RZ, TOK, U, U4, U16)
        pred = predict_full(mv, y_tr if args.contam > 0 else y, T)
        excess = y - pred
        arrays["ratio_local"] = topq_mean(excess).astype(np.float32)
        stat["local"] = dict(
            cal_cov=float(np.nanmean((excess[a:b] <= 0).astype(float))))
        stat["fit_loss"] = float(loss)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(op, meta_json=json.dumps(
        {**meta, "contam": args.contam, "variant": args.variant,
         "stats": stat}, default=str), **arrays)
    print(f"[OK] {sid} {args.variant} contam={args.contam} "
          f"{time.time() - t0:.0f}s", flush=True)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", choices=("full", "local"), default="full")
    ap.add_argument("--drops", action="store_true")
    ap.add_argument("--contam", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fams", default="")   # comma list of family substrings
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    ctx_dir = Path(args.contexts)
    out_dir = Path(args.out)
    fams = [f.strip().lower() for f in args.fams.split(",") if f.strip()]
    files = sorted(ctx_dir.glob("*.npz"))
    if fams:
        files = [f for f in files
                 if any(fam in f.name.lower() for fam in fams)]
    if args.limit:
        files = files[: args.limit]
    t0 = time.time()
    counts = {}
    for i, f in enumerate(files):
        try:
            st = run_stream(f, args, out_dir)
        except Exception as exc:
            st = "fail"
            print(f"[FAIL] {f.name}: {exc}", flush=True)
        counts[st] = counts.get(st, 0) + 1
        if (i + 1) % 100 == 0:
            print(f"[r45] {i + 1}/{len(files)} {counts} "
                  f"{time.time() - t0:.0f}s", flush=True)
    (out_dir / "DONE").write_text(json.dumps(dict(
        counts=counts, variant=args.variant, contam=args.contam,
        elapsed=round(time.time() - t0, 1))), encoding="utf-8")
    print(f"\n[R45-DONE] {counts} {time.time() - t0:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
