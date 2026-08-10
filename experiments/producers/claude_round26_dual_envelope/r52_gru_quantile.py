# -*- coding: utf-8 -*-
"""R52: learned conditional-quantile baselines for the envelope, trained
under the IDENTICAL protocol as A3-E (same contexts, anchor standardisation,
pinball q=0.99, 30 epochs, hidden 64, lr 1e-3, seed 42, same top-3 excess
score).  Two rungs:

  gru64   single-layer GRU over the standardized recent-64 window
          (the plain recurrent conditional quantile regressor the review
          asks for; information diet identical to A3-E's local expert)
  linqr   linear quantile regression on the same 64-step window
          (the simplest learned envelope)

Writes <out>/<sid>__r52.npz with ratio_gru64 / ratio_linqr.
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
from a3e_envelope import RECENT, STRIDE, build_anchor  # noqa: E402
from r45_train_variants import topq_mean, MIN_FIT_T  # noqa: E402

HIDDEN = 64
LR = 1e-3
EPOCHS = 30
BATCH = 4096
PRED_CHUNK = 2048
Q = 0.99
TARGET_FAMILIES = (
    "SWaT",
    "Eadro",
    "GAIA",
    "RCAEval",
    "DejaVu",
    "PetShop",
    "Nezha",
    "WADI",
    "LEMMA",
)


def valid_export(
    path: Path,
    expected_stream_id: str,
    expected_t: int,
    expected_seed: int,
) -> bool:
    """Return whether an r52 export satisfies the replay fairness contract."""
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=True) as export:
            if not {"meta_json", "ratio_gru64", "ratio_linqr"}.issubset(
                export.files
            ):
                return False
            meta = json.loads(str(export["meta_json"]))
            seed = meta.get("training_seed", meta.get("gate_seed"))
            if (
                meta.get("stream_id") != expected_stream_id
                or int(seed) != int(expected_seed)
            ):
                return False
            for key in ("ratio_gru64", "ratio_linqr"):
                score = np.asarray(export[key], dtype=np.float64)
                if score.ndim != 1 or len(score) != int(expected_t):
                    return False
                if not np.isfinite(score).any():
                    return False
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return False
    return True


def build_training_inventory(
    contexts: Path,
    output: Path,
    skip_dirs: tuple[Path, ...],
    entries: list[dict],
    seed: int,
    limit: int = 0,
    overwrite: bool = False,
) -> tuple[dict, list[dict]]:
    """Inventory exact manifest work, applying the limit after reuse checks."""
    missing = []
    reused_external = 0
    resumed_output = 0
    invalid_existing = 0
    for entry in sorted(entries, key=lambda item: item["relative_path"]):
        stream_id = entry["stream_id"]
        expected_t = int(entry["T"])
        context_path = contexts / entry["relative_path"]
        if not context_path.is_file():
            raise FileNotFoundError(context_path)
        with np.load(context_path, allow_pickle=True) as context:
            meta = json.loads(str(context["meta_json"]))
        if meta.get("stream_id") != stream_id:
            raise ValueError(f"context stream_id mismatch: {context_path}")
        target = output / f"{stream_id}__r52.npz"
        if not overwrite and valid_export(target, stream_id, expected_t, seed):
            resumed_output += 1
            continue
        if target.exists():
            invalid_existing += 1
        reused = False
        for skip_dir in skip_dirs:
            candidate = skip_dir / f"{stream_id}__r52.npz"
            if valid_export(candidate, stream_id, expected_t, seed):
                reused_external += 1
                reused = True
                break
        if reused:
            continue
        missing.append(
            {
                **entry,
                "context_path": str(context_path),
                "output_path": str(target),
            }
        )
    selected = missing[: int(limit)] if int(limit) > 0 else missing
    inventory = {
        "expected": len(entries),
        "seed": int(seed),
        "reused_external": reused_external,
        "resumed_output": resumed_output,
        "invalid_existing": invalid_existing,
        "missing_total": len(missing),
        "selected_for_training": len(selected),
        "limited": bool(limit and len(selected) < len(missing)),
        "skip_dirs": [str(path.resolve()) for path in skip_dirs],
        "output": str(output.resolve()),
        "selected_stream_ids": [item["stream_id"] for item in selected],
    }
    return inventory, selected


class QuantModel:
    def __init__(self, kind, seed):
        import torch
        from torch import nn
        torch.manual_seed(int(seed))
        torch.set_num_threads(2)
        self.torch = torch
        self.kind = kind
        self.dev = torch.device("cuda" if torch.cuda.is_available()
                                else "cpu")
        if kind == "gru64":
            self.gru = nn.GRU(1, HIDDEN, batch_first=True).to(self.dev)
            self.head = nn.Sequential(
                nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
                nn.Linear(HIDDEN, 1)).to(self.dev)
            params = list(self.gru.parameters()) + \
                list(self.head.parameters())
        else:
            self.lin = nn.Linear(RECENT, 1).to(self.dev)
            params = list(self.lin.parameters())
        self.opt = torch.optim.Adam(params, lr=LR)

    def _fwd(self, rz):
        t = self.torch
        import torch.nn.functional as F
        if self.kind == "gru64":
            h, _ = self.gru(rz.unsqueeze(-1))
            return F.softplus(self.head(h[:, -1])[:, 0])
        return F.softplus(self.lin(rz)[:, 0])

    def fit(self, RZ, U):
        t = self.torch
        g = t.Generator().manual_seed(0)
        N = len(RZ)
        for _ in range(EPOCHS):
            perm = t.randperm(N, generator=g).numpy()
            for i in range(0, N, BATCH):
                idx = perm[i:i + BATCH]
                rz = t.as_tensor(RZ[idx], dtype=t.float32, device=self.dev)
                u = t.as_tensor(U[idx], dtype=t.float32, device=self.dev)
                pred = self._fwd(rz)
                err = u - pred
                loss = t.maximum(Q * err, (Q - 1.0) * err).mean()
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()

    def predict(self, RZ):
        t = self.torch
        outs = []
        with t.no_grad():
            for i in range(0, len(RZ), BATCH):
                rz = t.as_tensor(RZ[i:i + BATCH], dtype=t.float32,
                                 device=self.dev)
                outs.append(self._fwd(rz).cpu().numpy())
        return np.concatenate(outs)


def build_lite(y, ts, anchors_step=16):
    wins = sliding_window_view(y, RECENT, axis=0)
    anchors = {}
    RZ, U = [], []
    for t in ts:
        ap = (t // anchors_step) * anchors_step
        if ap not in anchors:
            anchors[ap] = build_anchor(y, ap)
        m, s = anchors[ap]
        rz = (wins[t - RECENT] - m[:, None]) / s[:, None]
        u = (y[t] - m) / s
        keep = np.isfinite(u)
        if not keep.any():
            continue
        RZ.append(np.nan_to_num(rz[keep], nan=0.0))
        U.append(u[keep])
    if not RZ:
        return None
    return (np.concatenate(RZ).astype(np.float32),
            np.concatenate(U).astype(np.float32))


def predict_lite(model, y, T):
    d = y.shape[1]
    wins = sliding_window_view(y, RECENT, axis=0)
    pred = np.full((T, d), np.nan)
    anchors = {}
    for c0 in range(RECENT, T, PRED_CHUNK):
        c1 = min(c0 + PRED_CHUNK, T)
        RZ, MS = [], []
        for t in range(c0, c1):
            ap = max((t // STRIDE) * STRIDE, RECENT)
            if ap not in anchors:
                anchors[ap] = build_anchor(y, ap)
            m, s = anchors[ap]
            rz = (wins[t - RECENT] - m[:, None]) / s[:, None]
            RZ.append(np.nan_to_num(rz, nan=0.0))
            MS.append((m, s))
        u = model.predict(np.concatenate(RZ).astype(np.float32))
        u = u.reshape(c1 - c0, d)
        for i, t in enumerate(range(c0, c1)):
            m, s = MS[i]
            pred[t] = m + s * u[i]
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fams", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--manifest",
        default=str(HERE / "remote_4090" / "context_manifest.json"),
    )
    ap.add_argument("--skip-dir", action="append", default=[])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    ctx = Path(args.contexts)
    out = Path(args.out)
    fams = [f.strip().lower() for f in args.fams.split(",") if f.strip()]
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    entries = list(manifest["files"])
    if fams:
        entries = [
            entry
            for entry in entries
            if entry["dataset_family"].lower() in fams
        ]
    else:
        entries = [
            entry for entry in entries if entry["dataset_family"] in TARGET_FAMILIES
        ]
        if len(entries) != 2012 or {
            entry["dataset_family"] for entry in entries
        } != set(TARGET_FAMILIES):
            raise ValueError("default r52 panel must be exact 2012-stream nine-family set")
    out.mkdir(parents=True, exist_ok=True)
    inventory, selected = build_training_inventory(
        contexts=ctx,
        output=out,
        skip_dirs=tuple(Path(path) for path in args.skip_dir),
        entries=entries,
        seed=args.seed,
        limit=args.limit,
        overwrite=args.overwrite,
    )
    inventory["manifest"] = str(Path(args.manifest).resolve())
    inventory["manifest_aggregate_sha256"] = manifest.get("aggregate_sha256")
    (out / "INVENTORY.json").write_text(
        json.dumps(inventory, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"[r52-inventory] {inventory}", flush=True)
    t0 = time.time()
    counts = {}
    for i, item in enumerate(selected):
        f = Path(item["context_path"])
        try:
            z = np.load(f, allow_pickle=True)
            meta = json.loads(str(z["meta_json"]))
            sid = meta["stream_id"]
            op = out / f"{sid}__r52.npz"
            y = np.asarray(z["y"], np.float64)
            a, b, T = int(z["a"]), int(z["b"]), int(z["T"])
            if sid != item["stream_id"] or T != int(item["T"]):
                raise ValueError(f"manifest/context mismatch for {sid}")
            fit_rows = np.asarray(z["fit_rows"], bool)
            ts = np.where(fit_rows & (np.arange(T) < a))[0]
            ts = ts[ts >= RECENT + 8]
            if len(ts) < MIN_FIT_T:
                counts["thin"] = counts.get("thin", 0) + 1
                continue
            built = build_lite(y, ts)
            if built is None:
                counts["nosamples"] = counts.get("nosamples", 0) + 1
                continue
            RZ, U = built
            arrays = {}
            for kind in ("gru64", "linqr"):
                mv = QuantModel(kind, args.seed)
                mv.fit(RZ, U)
                pred = predict_lite(mv, y, T)
                arrays[f"ratio_{kind}"] = topq_mean(y - pred).astype(
                    np.float32)
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(op, meta_json=json.dumps(
                {
                    **meta,
                    "baseline": "r52",
                    "training_seed": int(args.seed),
                    "protocol": {
                        "recent": RECENT,
                        "anchor_stride": STRIDE,
                        "quantile": Q,
                        "epochs": EPOCHS,
                        "hidden": HIDDEN,
                        "learning_rate": LR,
                        "score_reduction": "topq_mean",
                    },
                }, default=str), **arrays)
            counts["ok"] = counts.get("ok", 0) + 1
            if counts["ok"] % 50 == 0 or i < 3:
                print(f"[OK] {sid} {time.time() - t0:.0f}s", flush=True)
        except Exception as exc:
            counts["fail"] = counts.get("fail", 0) + 1
            print(f"[FAIL] {f.name}: {exc}", flush=True)
        if (i + 1) % 100 == 0:
            print(f"[r52] {i + 1}/{len(selected)} {counts} "
                  f"{time.time() - t0:.0f}s", flush=True)
    done = dict(counts=counts, elapsed=round(time.time() - t0, 1))
    (out / "DONE").write_text(
        json.dumps(done, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    inventory["training_result"] = done
    (out / "INVENTORY.json").write_text(
        json.dumps(inventory, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"\n[R52-DONE] {counts} {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
