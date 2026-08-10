"""Deterministic training and scoring for PACE and same-evidence controls."""

from __future__ import annotations

import json
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view

from .features import topq_mean
from .memory import (
    QUERY_LENGTH,
    REFRESH_STRIDE,
    build_anchor,
    build_memory_tokens,
    standardize_recent_and_tokens,
)
from .model import (
    PINBALL_QUANTILE,
    GRUQuantileEnvelope,
    LinearQuantileEnvelope,
    PACEEnvelope,
)


MIN_FIT_TIMES = 32
TRAIN_ANCHOR_STRIDE = 16
PREDICTION_CHUNK = 2048


def seed_everything(seed: int) -> None:
    """Set all local RNGs and deterministic CPU behaviour."""

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def pinball_loss(prediction: torch.Tensor, target: torch.Tensor, q: float = PINBALL_QUANTILE) -> torch.Tensor:
    error = target - prediction
    return torch.maximum(q * error, (q - 1.0) * error).mean()


def fit_envelope(
    model: torch.nn.Module,
    recent: np.ndarray,
    tokens: np.ndarray | None,
    target: np.ndarray,
    *,
    epochs: int = 30,
    batch_size: int = 4096,
    learning_rate: float = 1e-3,
    seed: int,
) -> dict[str, Any]:
    """Fit a quantile envelope using the frozen shuffle and pinball protocol."""

    seed_everything(seed)
    recent = np.asarray(recent, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    token_array = None if tokens is None else np.asarray(tokens, dtype=np.float32)
    if len(recent) != len(target) or (token_array is not None and len(token_array) != len(target)):
        raise ValueError("training arrays have inconsistent lengths")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=float(learning_rate))
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(0)
    final_loss = float("nan")
    for _ in range(int(epochs)):
        permutation = torch.randperm(len(recent), generator=generator).numpy()
        losses = []
        for start in range(0, len(recent), int(batch_size)):
            index = permutation[start : start + int(batch_size)]
            recent_batch = torch.as_tensor(recent[index], dtype=torch.float32, device=device)
            target_batch = torch.as_tensor(target[index], dtype=torch.float32, device=device)
            if token_array is None:
                prediction = model(recent_batch)
            else:
                token_batch = torch.as_tensor(token_array[index], dtype=torch.float32, device=device)
                prediction = model(recent_batch, token_batch)
            loss = pinball_loss(prediction, target_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        final_loss = float(np.mean(losses))
    return {
        "schema_version": "pace-training-record-v1",
        "seed": int(seed),
        "device": str(device),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "samples": int(len(recent)),
        "pinball_quantile": PINBALL_QUANTILE,
        "final_loss": final_loss,
    }


def make_synthetic_training_batch(seed: int, samples: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    recent = rng.normal(size=(samples, QUERY_LENGTH)).astype(np.float32)
    tokens = rng.normal(size=(samples, 8, 10)).astype(np.float32)
    target = np.maximum(0.0, recent[:, -8:].mean(axis=1) + 1.5).astype(np.float32)
    return recent, tokens, target


def build_training_samples(
    y: np.ndarray,
    times: np.ndarray,
    horizon_limit: int,
    layout: str = "paper",
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Port the paper's channel-independent fit-prefix sample construction."""

    y = np.asarray(y, dtype=np.float64)
    times = np.asarray(times, dtype=int)
    windows = sliding_window_view(y, QUERY_LENGTH, axis=0)
    cache: dict[int, tuple[tuple[np.ndarray, np.ndarray], np.ndarray]] = {}
    recent_rows, token_rows, targets = [], [], []
    for time_index in times:
        if time_index < QUERY_LENGTH or time_index >= horizon_limit:
            continue
        anchor_point = (int(time_index) // TRAIN_ANCHOR_STRIDE) * TRAIN_ANCHOR_STRIDE
        if anchor_point not in cache:
            cache[anchor_point] = (
                build_anchor(y, anchor_point),
                build_memory_tokens(y, anchor_point, layout),
            )
        (median, scale), memory = cache[anchor_point]
        recent, tokens = standardize_recent_and_tokens(
            windows[int(time_index) - QUERY_LENGTH].copy(), memory, median, scale
        )
        target = (y[int(time_index)] - median) / scale
        keep = np.isfinite(target)
        if keep.any():
            recent_rows.append(recent[keep])
            token_rows.append(tokens[:, keep].transpose(1, 0, 2))
            targets.append(target[keep])
    if not recent_rows:
        return None
    return (
        np.concatenate(recent_rows).astype(np.float32),
        np.concatenate(token_rows).astype(np.float32),
        np.concatenate(targets).astype(np.float32),
    )


def predict_series(
    model: torch.nn.Module,
    y: np.ndarray,
    layout: str = "paper",
) -> np.ndarray:
    """Generate a causal channel-wise envelope for a complete stream."""

    y = np.asarray(y, dtype=np.float64)
    total, channels = y.shape
    windows = sliding_window_view(y, QUERY_LENGTH, axis=0)
    prediction = np.full((total, channels), np.nan, dtype=np.float64)
    cache: dict[int, tuple[tuple[np.ndarray, np.ndarray], np.ndarray]] = {}
    device = next(model.parameters()).device
    for chunk_start in range(QUERY_LENGTH, total, PREDICTION_CHUNK):
        chunk_stop = min(chunk_start + PREDICTION_CHUNK, total)
        recent_rows, token_rows, anchors = [], [], []
        for time_index in range(chunk_start, chunk_stop):
            anchor_point = max((time_index // REFRESH_STRIDE) * REFRESH_STRIDE, QUERY_LENGTH)
            if anchor_point not in cache:
                cache[anchor_point] = (
                    build_anchor(y, anchor_point),
                    build_memory_tokens(y, anchor_point, layout),
                )
            (median, scale), memory = cache[anchor_point]
            recent, tokens = standardize_recent_and_tokens(
                windows[time_index - QUERY_LENGTH].copy(), memory, median, scale
            )
            recent_rows.append(recent)
            token_rows.append(tokens.transpose(1, 0, 2))
            anchors.append((median, scale))
        recent_array = torch.as_tensor(
            np.concatenate(recent_rows).astype(np.float32), device=device
        )
        with torch.no_grad():
            if isinstance(model, PACEEnvelope):
                token_array = torch.as_tensor(
                    np.concatenate(token_rows).astype(np.float32), device=device
                )
                standardized = model(recent_array, token_array)
            else:
                standardized = model(recent_array)
        standardized = standardized.cpu().numpy().reshape(chunk_stop - chunk_start, channels)
        for row, time_index in enumerate(range(chunk_start, chunk_stop)):
            median, scale = anchors[row]
            prediction[time_index] = median + scale * standardized[row]
    return prediction


def load_context(path: str | Path) -> dict[str, Any]:
    """Load the declared training-context schema without importing workspace code."""

    with np.load(Path(path), allow_pickle=False) as context:
        required = {"y", "a", "b", "T", "fit_rows", "meta_json"}
        missing = required - set(context.files)
        if missing:
            raise ValueError(f"context is missing arrays: {sorted(missing)}")
        data = {
            "y": np.asarray(context["y"], dtype=np.float64),
            "a": int(context["a"]),
            "b": int(context["b"]),
            "T": int(context["T"]),
            "fit_rows": np.asarray(context["fit_rows"], dtype=bool),
            "meta": json.loads(str(context["meta_json"])),
        }
    if data["y"].shape[0] != data["T"] or data["fit_rows"].shape != (data["T"],):
        raise ValueError("context length mismatch")
    return data


def environment_record() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "platform": platform.platform(),
    }


def score_context(
    context_path: str | Path,
    *,
    seed: int,
    variant: str,
    epochs: int = 30,
    device: str = "cpu",
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Fit one current-paper PACE variant and return the reduced gate score."""

    context = load_context(context_path)
    times = np.where(
        context["fit_rows"] & (np.arange(context["T"]) < context["a"])
    )[0]
    times = times[times >= QUERY_LENGTH + 8]
    if len(times) < MIN_FIT_TIMES:
        raise ValueError("context has too few eligible fit-normal times")
    layout = "pooled_history" if variant == "pooled_history" else "paper"
    built = build_training_samples(context["y"], times, context["a"], layout=layout)
    if built is None:
        raise ValueError("context produced no finite samples")
    recent, tokens, target = built
    model = PACEEnvelope(seed=seed, variant=variant, device=device)
    record = fit_envelope(model, recent, tokens, target, epochs=epochs, seed=seed)
    envelope = predict_series(model, context["y"], layout=layout)
    score = topq_mean(context["y"] - envelope).astype(np.float32)
    metadata = {
        **context["meta"],
        "schema_version": "pace-score-v1",
        "variant": variant,
        "training_seed": int(seed),
        "architecture": "memory_only",
        "environment": environment_record(),
    }
    return score, metadata, record


def score_control_context(
    context_path: str | Path,
    *,
    seed: int = 42,
    kind: str,
    epochs: int = 30,
    device: str = "cpu",
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Fit GRU-64 or linear QR under the seed-42 same-evidence protocol."""

    if kind not in {"gru64", "linear_qr"}:
        raise ValueError(f"unknown same-evidence control: {kind}")
    context = load_context(context_path)
    times = np.where(
        context["fit_rows"] & (np.arange(context["T"]) < context["a"])
    )[0]
    times = times[times >= QUERY_LENGTH + 8]
    if len(times) < MIN_FIT_TIMES:
        raise ValueError("context has too few eligible fit-normal times")
    built = build_training_samples(context["y"], times, context["a"], layout="paper")
    if built is None:
        raise ValueError("context produced no finite samples")
    recent, _, target = built
    model = (
        GRUQuantileEnvelope(seed=seed, device=device)
        if kind == "gru64"
        else LinearQuantileEnvelope(seed=seed, device=device)
    )
    record = fit_envelope(model, recent, None, target, epochs=epochs, seed=seed)
    envelope = predict_series(model, context["y"], layout="paper")
    score = topq_mean(context["y"] - envelope).astype(np.float32)
    metadata = {
        **context["meta"],
        "schema_version": "pace-same-evidence-score-v1",
        "control": kind,
        "training_seed": int(seed),
        "same_evidence_scope": "seed42-567-stream-four-family",
        "environment": environment_record(),
    }
    return score, metadata, record
