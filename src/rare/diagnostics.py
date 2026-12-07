"""Scalar-only, past-only diagnostics for the RARE Historical Context encoder."""

from __future__ import annotations

import numpy as np


def _as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def reduce_model_diagnostics(
    attention,
    query,
    embedded_memory,
    valid_rows=None,
) -> dict[str, np.ndarray]:
    """Reduce attention/query/memory tensors to scalar diagnostics per batch item."""

    weights = _as_numpy(attention)
    query_array = _as_numpy(query)
    memory = _as_numpy(embedded_memory)
    if weights.ndim != 2 or query_array.ndim != 2 or memory.ndim != 3:
        raise ValueError("diagnostic tensors have incompatible ranks")
    if weights.shape[:2] != memory.shape[:2] or query_array.shape[0] != weights.shape[0]:
        raise ValueError("diagnostic tensor batch dimensions differ")
    if valid_rows is None:
        history_valid = np.ones_like(weights, dtype=bool)
    else:
        history_valid = _as_numpy(valid_rows).astype(bool)
        if history_valid.shape != weights.shape:
            raise ValueError("valid_rows shape differs from attention")
    history_valid = history_valid.copy()
    if history_valid.shape[1]:
        history_valid[:, 0] = False
    finite = np.isfinite(weights)
    safe = np.where(finite, np.maximum(weights, 0.0), 0.0)
    normalizer = safe.sum(axis=1, keepdims=True)
    normalized = np.divide(safe, normalizer, out=np.zeros_like(safe), where=normalizer > 0)
    count = np.maximum(finite.sum(axis=1), 1)
    entropy = -np.sum(
        np.where(normalized > 0, normalized * np.log(np.maximum(normalized, 1e-12)), 0.0),
        axis=1,
    )
    entropy = np.divide(entropy, np.log(count), out=np.zeros_like(entropy), where=count > 1)
    ordered = np.sort(np.where(finite, normalized, -np.inf), axis=1)
    maximum = np.max(normalized, axis=1)
    second = np.where(count > 1, ordered[:, -2], 0.0)
    margin = maximum - second
    effective = np.exp(entropy * np.log(count))
    retrieved = np.sum(normalized[:, :, None] * memory, axis=1)
    query_norm = np.linalg.norm(query_array, axis=1)
    retrieved_norm = np.linalg.norm(retrieved, axis=1)
    cosine = np.divide(
        np.sum(query_array * retrieved, axis=1),
        query_norm * retrieved_norm,
        out=np.full(len(query_array), np.nan),
        where=(query_norm > 1e-12) & (retrieved_norm > 1e-12),
    )
    memory_norm = np.linalg.norm(memory, axis=2)
    row_cosine = np.divide(
        np.sum(query_array[:, None, :] * memory, axis=2),
        query_norm[:, None] * memory_norm,
        out=np.full_like(weights, np.nan),
        where=(query_norm[:, None] > 1e-12) & (memory_norm > 1e-12) & finite & history_valid,
    )
    recurrence_candidates = np.where(np.isfinite(row_cosine), row_cosine, -np.inf)
    recurrence = np.max(recurrence_candidates, axis=1)
    recurrence[~np.isfinite(row_cosine).any(axis=1)] = np.nan
    uniform = np.divide(
        1.0,
        count,
        out=np.full_like(count, np.inf, dtype=np.float64),
        where=normalizer[:, 0] > 0,
    )
    selected = finite & history_valid & (normalized >= uniform[:, None])
    row_index = np.arange(weights.shape[1], dtype=np.float64)[None, :]
    shortest = np.min(np.where(selected, row_index, np.inf), axis=1)
    longest = np.max(np.where(selected, row_index, -np.inf), axis=1)
    shortest[~selected.any(axis=1)] = np.nan
    longest[~selected.any(axis=1)] = np.nan
    return {
        "attention_entropy": entropy.astype(np.float32),
        "attention_max": maximum.astype(np.float32),
        "attention_margin": margin.astype(np.float32),
        "effective_rows": effective.astype(np.float32),
        "query_memory_cosine": cosine.astype(np.float32),
        "memory_recurrence_score": recurrence.astype(np.float32),
        "valid_scale_count": history_valid.sum(axis=1).astype(np.float32),
        "valid_scale_fraction": (
            history_valid.sum(axis=1) / max(weights.shape[1] - 1, 1)
        ).astype(np.float32),
        "compatibility_weight": normalized[:, 0].astype(np.float32),
        "shortest_selected_scale": shortest.astype(np.float32),
        "longest_selected_scale": longest.astype(np.float32),
    }


def summarize_past_only_drift(y: np.ndarray, time_index: int, epsilon: float = 1e-6) -> dict[str, float]:
    """Compute strictly past-only regime-drift diagnostics using rows before ``t``."""

    values = np.asarray(y, dtype=np.float64)
    t = int(time_index)
    if values.ndim != 2 or not 0 <= t <= len(values):
        raise ValueError("y/time_index shape mismatch")
    if t < 1088:
        return {
            name: float("nan")
            for name in (
                "median_anchor_shift",
                "iqr_anchor_shift",
                "median_512_shift",
                "q99_512_shift",
                "anchor_512_gap",
                "regime_drift_score",
            )
        }
    current = values[t - 1024 : t]
    previous = values[t - 1088 : t - 64]
    recent = values[t - 512 : t]
    prior_recent = values[t - 1024 : t - 512]
    current_m = np.nanmedian(current, axis=0)
    current_v = np.maximum(np.nanquantile(current, 0.75, axis=0) - np.nanquantile(current, 0.25, axis=0), 1e-3)
    previous_m = np.nanmedian(previous, axis=0)
    previous_v = np.maximum(np.nanquantile(previous, 0.75, axis=0) - np.nanquantile(previous, 0.25, axis=0), 1e-3)
    recent_m = np.nanmedian(recent, axis=0)
    prior_m = np.nanmedian(prior_recent, axis=0)
    recent_q = np.nanquantile(recent, 0.99, axis=0)
    prior_q = np.nanquantile(prior_recent, 0.99, axis=0)
    denominator = current_v + float(epsilon)
    components = {
        "median_anchor_shift": np.nanmedian(np.abs(current_m - previous_m) / denominator),
        "iqr_anchor_shift": np.nanmedian(np.abs(current_v - previous_v) / denominator),
        "median_512_shift": np.nanmedian(np.abs(recent_m - prior_m) / denominator),
        "q99_512_shift": np.nanmedian(np.abs(recent_q - prior_q) / denominator),
        "anchor_512_gap": np.nanmedian(np.abs(current_m - recent_m) / denominator),
    }
    components["regime_drift_score"] = float(np.nanmedian(list(components.values())))
    return {name: float(value) for name, value in components.items()}
