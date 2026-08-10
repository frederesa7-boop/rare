# -*- coding: utf-8 -*-
"""R66: retrain the CLEAN two-expert (local + multiscale-memory) A3-E envelope.

mode="dual2" physically removes the trend branch and the dead third gate logit
(the checkpoint-compatibility slot); the gate is a strict softmax over
[local, memory]. Semantics otherwise identical to the deployed trend-free core:
A3EModel(hidden=64, lr=1e-3, "a3e", mode="dual2"), 30 epochs, no trend drop,
ratio_notrend = topq_mean(y - prediction).

Usage:
  python r66_train_2branch.py --seed 42 --contexts <dir> --out <dir>       # full
  python r66_train_2branch.py --seed 42 --smoke 5                          # verify

Smoke trains N GAIA/SWaT streams and reports per-stream Pearson corr of the
dual2 ratio vs the frozen zeroed-trend ratio in results/notrend_s42 (should be
~1.0 if the clean 2-branch reproduces the zeroed-trend model).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# locate a3e_envelope/r45 whether this file sits in the round26 dir (code under
# ./remote_4090/) or inside the bundle dir itself (code alongside).
for _p in (HERE / "remote_4090", HERE):
    if (_p / "a3e_envelope.py").exists():
        sys.path.insert(0, str(_p))
        break
from a3e_envelope import A3EModel, RECENT  # noqa: E402
from r45_train_variants import (  # noqa: E402
    HIDDEN, LR, MIN_FIT_T, build_samples, predict_full, topq_mean)

DEFAULT_CTX = HERE / "results" / "contexts"
FROZEN = HERE / "results" / "notrend_s42"


def train_one_2branch(context_path: Path, seed: int, drop=None, mode="dual2"):
    """mode='dual2': clean 2-logit gate; mode='dual': main 3-logit gate.
    drop=None: full; 'regime': -memory; 'local': -local; 'trend': trend-free
    (main); 'memoryonly': strict memory-only (zeros local+trend, mode='dual')."""
    with np.load(context_path, allow_pickle=True) as z:
        y = np.asarray(z["y"], np.float64)
        a, b, total = int(z["a"]), int(z["b"]), int(z["T"])
        fit_rows = np.asarray(z["fit_rows"], bool)
        meta = json.loads(str(z["meta_json"]))
    ts = np.where(fit_rows & (np.arange(total) < a))[0]
    ts = ts[ts >= RECENT + 8]
    if len(ts) < MIN_FIT_T:
        return "thin", None, meta
    built = build_samples(y, ts, horizon_lim=a)
    if built is None:
        return "nosamples", None, meta
    RZ, TOK, U, U4, U16 = built
    model = A3EModel(HIDDEN, seed, LR, "a3e", mode=mode)
    if drop:
        model.train_drop = drop                              # ablate at train too
    model.fit(RZ, TOK, U, U4, U16)
    prediction = predict_full(model, y, total, drop_expert=drop)
    ratio = topq_mean(y - prediction).astype(np.float32)
    return "ok", ratio, meta


def write_result(out_dir: Path, sid: str, ratio, meta, seed):
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"{sid}__r55.npz", ratio_notrend=ratio,
        meta_json=json.dumps({**meta, "variant": "notrend2branch",
                              "training_seed": seed, "architecture": "dual2"},
                             default=str))


def smoke(seed: int, n: int):
    cands = sorted([p for p in DEFAULT_CTX.glob("continuous__GAIA__*.npz")]
                   + [p for p in DEFAULT_CTX.glob("continuous__swat__*.npz")])[:n]
    print(f"smoke on {len(cands)} streams (seed {seed})")
    for p in cands:
        t0 = time.time()
        status, ratio, meta = train_one_2branch(p, seed)
        if status != "ok":
            print(f"  {p.stem}: {status}"); continue
        sid = meta["stream_id"]
        frozen = FROZEN / f"{sid}__r55.npz"
        corr = float("nan")
        if frozen.is_file():
            with np.load(frozen, allow_pickle=True) as z:
                r0 = np.asarray(z["ratio_notrend"], np.float64)
            m = np.isfinite(ratio) & np.isfinite(r0)
            if m.sum() > 10:
                corr = float(np.corrcoef(ratio[m], r0[m])[0, 1])
        print(f"  {sid}: ok {time.time()-t0:.0f}s  corr(dual2, zeroed-trend s42)={corr:.4f}")


def full(seed: int, contexts: Path, out: Path, drop=None, mode="dual2"):
    files = sorted(contexts.glob("*.npz"))
    print(f"retrain seed={seed} mode={mode} drop={drop}  {len(files)} contexts -> {out}")
    t0 = time.time(); counts = {"ok": 0, "thin": 0, "nosamples": 0, "fail": 0, "skip": 0}
    for i, p in enumerate(files, 1):
        sid = p.stem
        outp = out / f"{sid}__r55.npz"
        if outp.is_file():
            try:
                with np.load(outp, allow_pickle=True) as z:
                    if np.asarray(z["ratio_notrend"]).size:
                        counts["skip"] += 1; continue
            except Exception:
                pass
        try:
            status, ratio, meta = train_one_2branch(p, seed, drop, mode)
            if status == "ok":
                write_result(out, meta["stream_id"], ratio, meta, seed)
            counts[status] = counts.get(status, 0) + 1
        except Exception as exc:
            counts["fail"] += 1
            print(f"[FAIL] {sid}: {exc}", flush=True)
        if i % 100 == 0:
            print(f"[r66] seed{seed} {i}/{len(files)} {counts} {time.time()-t0:.0f}s", flush=True)
    (out / "DONE.json").write_text(json.dumps(
        {"seed": seed, "counts": counts, "elapsed": round(time.time()-t0, 1)}),
        encoding="utf-8")
    print(f"[R66-DONE] seed={seed} {counts} {time.time()-t0:.0f}s -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--contexts", default=str(DEFAULT_CTX))
    ap.add_argument("--out", default="")
    ap.add_argument("--mode", default="dual2", choices=["dual2", "dual"])
    ap.add_argument("--drop", default="", choices=["", "regime", "local", "trend", "memoryonly"])
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()
    drop = args.drop or None
    if args.smoke:
        smoke(args.seed, args.smoke)
    else:
        tag = {"regime": "_nomem", "local": "_nolocal",
               "memoryonly": "_memonly"}.get(args.drop, "")
        out = Path(args.out) if args.out else HERE / "results" / f"twobranch_s{args.seed}{tag}"
        full(args.seed, Path(args.contexts), out, drop, args.mode)


if __name__ == "__main__":
    main()
