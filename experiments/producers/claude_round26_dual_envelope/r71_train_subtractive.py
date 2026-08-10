# -*- coding: utf-8 -*-
"""Train one strictly subtractive variant of the final memory-only PACE core.

The script does not add a branch or decision layer.  The formal paper scope is
limited to three variants that start from the current eight-row memory-only
training contract and remove one explanatory capacity:

  no_gate        use h=h_M while preserving the current stored memory rows
  no_query       replace learned attention by uniform weights over those rows
  pooled_history collapse the full history horizon to one token

The default score key remains ``ratio_notrend`` so the unchanged deterministic
benchmark can consume each validated result store.  The strict7 run also
exports a same-model ``ratio_frozen_nogate`` mechanism audit.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REMOTE = HERE / "remote_4090"
for path in (REMOTE, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from a3e_envelope import RECENT  # noqa: E402
from r45_train_variants import HIDDEN, LR, MIN_FIT_T, topq_mean  # noqa: E402
from r70_subtractive_core import (  # noqa: E402
    SubtractiveA3EModel,
    build_subtractive_samples,
    fixed_fit_anchor,
    predict_subtractive,
)


DEFAULT_CONTEXTS = HERE / "results" / "contexts"
RESULT_SCHEMA = "pace-subtractive-result-v1"
FORMAL_VARIANTS = ("no_gate", "no_query", "pooled_history")


def write_variant_result(
    out_dir: Path,
    stream_id: str,
    ratio: np.ndarray,
    meta: dict,
    seed: int,
    core_variant: str,
    frozen_no_gate: np.ndarray | None = None,
) -> Path:
    """Write one atomic, evaluator-compatible subtractive result."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stream_id}__r55.npz"
    payload = {
        "ratio_notrend": np.asarray(ratio, dtype=np.float32),
        "meta_json": json.dumps(
            {
                **meta,
                "schema_version": RESULT_SCHEMA,
                "variant": "subtractive_final_core",
                "core_variant": core_variant,
                "training_seed": int(seed),
                "architecture": "memory_only_subtractive",
            },
            default=str,
            sort_keys=True,
        ),
    }
    if frozen_no_gate is not None:
        payload["ratio_frozen_nogate"] = np.asarray(
            frozen_no_gate, dtype=np.float32
        )
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **payload)
    temporary.replace(path)
    return path


def validate_variant_result(
    path: Path,
    stream_id: str,
    seed: int,
    core_variant: str,
    expected_length: int,
) -> tuple[bool, str]:
    """Fail closed on the score and provenance fields used by evaluation."""
    path = Path(path)
    if not path.is_file():
        return False, "missing result"
    try:
        with np.load(path, allow_pickle=True) as result:
            if "ratio_notrend" not in result.files or "meta_json" not in result.files:
                return False, "missing required arrays"
            ratio = np.asarray(result["ratio_notrend"])
            meta = json.loads(str(result["meta_json"]))
    except Exception as exc:  # noqa: BLE001
        return False, f"unreadable result: {exc}"
    if ratio.shape != (int(expected_length),):
        return False, f"ratio length mismatch: {ratio.shape}"
    expected = {
        "schema_version": RESULT_SCHEMA,
        "stream_id": stream_id,
        "training_seed": int(seed),
        "core_variant": core_variant,
        "architecture": "memory_only_subtractive",
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            return False, f"{key} mismatch: {meta.get(key)!r} != {value!r}"
    return True, ""


def train_one_variant(
    context_path: Path,
    seed: int,
    core_variant: str,
):
    """Fit and score one stream under a single subtractive definition."""
    with np.load(context_path, allow_pickle=True) as context:
        y = np.asarray(context["y"], dtype=np.float64)
        fit_end = int(context["a"])
        total = int(context["T"])
        fit_rows = np.asarray(context["fit_rows"], dtype=bool)
        meta = json.loads(str(context["meta_json"]))
    times = np.where(fit_rows & (np.arange(total) < fit_end))[0]
    times = times[times >= RECENT + 8]
    if len(times) < MIN_FIT_T:
        return "thin", None, meta, None
    anchor = (
        fixed_fit_anchor(y, fit_rows, fit_end)
        if core_variant == "fixed_anchor"
        else None
    )
    built = build_subtractive_samples(
        y,
        times,
        fit_end,
        core_variant,
        fixed_anchor=anchor,
    )
    if built is None:
        return "nosamples", None, meta, None
    recent, tokens, target, target4, target16 = built
    model = SubtractiveA3EModel(HIDDEN, seed, LR, core_variant)
    model.fit(recent, tokens, target, target4, target16)
    prediction = predict_subtractive(
        model, y, total, core_variant, fixed_anchor=anchor
    )
    ratio = topq_mean(y - prediction).astype(np.float32)

    frozen_no_gate = None
    if core_variant == "strict7":
        model.core_variant = "no_gate"
        intervention = predict_subtractive(model, y, total, "strict7")
        frozen_no_gate = topq_mean(y - intervention).astype(np.float32)
        model.core_variant = "strict7"
    return "ok", ratio, meta, frozen_no_gate


def run_full(
    seed: int,
    core_variant: str,
    contexts: Path,
    out_dir: Path,
    limit: int = 0,
) -> dict:
    files = sorted(Path(contexts).glob("*.npz"))
    if limit:
        files = files[: int(limit)]
    counts = {"ok": 0, "thin": 0, "nosamples": 0, "fail": 0, "skip": 0}
    started = time.time()
    for index, context_path in enumerate(files, 1):
        stream_id = context_path.stem
        output_path = Path(out_dir) / f"{stream_id}__r55.npz"
        if output_path.is_file():
            try:
                with np.load(context_path, allow_pickle=True) as context:
                    expected_length = int(context["T"])
                    meta = json.loads(str(context["meta_json"]))
                valid, _ = validate_variant_result(
                    output_path,
                    meta["stream_id"],
                    seed,
                    core_variant,
                    expected_length,
                )
                if valid:
                    counts["skip"] += 1
                    continue
            except Exception:
                pass
        try:
            status, ratio, meta, frozen = train_one_variant(
                context_path, seed, core_variant
            )
            if status == "ok":
                write_variant_result(
                    Path(out_dir),
                    meta["stream_id"],
                    ratio,
                    meta,
                    seed,
                    core_variant,
                    frozen_no_gate=frozen,
                )
            counts[status] = counts.get(status, 0) + 1
        except Exception as exc:  # noqa: BLE001
            counts["fail"] += 1
            print(f"[FAIL] {stream_id}: {exc}", flush=True)
        if index % 100 == 0:
            print(
                f"[r71] {core_variant} seed{seed} {index}/{len(files)} "
                f"{counts} {time.time() - started:.0f}s",
                flush=True,
            )
    done = {
        "schema_version": "pace-subtractive-done-v1",
        "seed": int(seed),
        "core_variant": core_variant,
        "contexts": len(files),
        "counts": counts,
        "elapsed": round(time.time() - started, 1),
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "DONE.json").write_text(
        json.dumps(done, indent=2, sort_keys=True), encoding="utf-8"
    )
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, choices=[42, 43, 44])
    parser.add_argument(
        "--variant",
        required=True,
        choices=FORMAL_VARIANTS,
    )
    parser.add_argument("--contexts", default=str(DEFAULT_CONTEXTS))
    parser.add_argument("--out", default="")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    out_dir = (
        Path(args.out)
        if args.out
        else HERE / "results" / f"r71_{args.variant}_s{args.seed}"
    )
    done = run_full(
        args.seed,
        args.variant,
        Path(args.contexts),
        out_dir,
        limit=args.limit,
    )
    print(f"[R71-DONE] {json.dumps(done, sort_keys=True)} -> {out_dir}")


if __name__ == "__main__":
    main()
