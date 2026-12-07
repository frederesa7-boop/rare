"""Deterministic fit-prefix training and causal scoring for RARE Historical Context."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view

from .encoder import (
    PINBALL_QUANTILE,
    QUANTILES,
    PACEEnvelope,
    PACEV2Envelope,
    multi_quantile_pinball,
)
from .features import topq_mean
from .memory import (
    QUERY_LENGTH,
    REFRESH_STRIDE,
    build_anchor,
    build_memory_tokens,
    standardize_recent_and_tokens,
)


MIN_FIT_TIMES = 32
TRAIN_ANCHOR_STRIDE = 16
PREDICTION_CHUNK = 2048


def seed_everything(seed: int) -> None:
    """Set deterministic RNG state for reproducible CPU/GPU training."""

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def pinball_loss(prediction: torch.Tensor, target: torch.Tensor, q: float = PINBALL_QUANTILE) -> torch.Tensor:
    error = target - prediction
    return torch.maximum(q * error, (q - 1.0) * error).mean()


def build_training_samples(
    y: np.ndarray,
    times: np.ndarray,
    horizon_limit: int,
    layout: str = "paper",
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Construct channel-independent causal fit-prefix training samples."""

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


def fit_mq_envelope(
    model: PACEV2Envelope,
    recent: np.ndarray,
    tokens: np.ndarray,
    target: np.ndarray,
    *,
    epochs: int = 30,
    batch_size: int = 4096,
    learning_rate: float = 1e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit the RARE Historical Context MQ encoder with multi-quantile pinball loss."""

    seed_everything(seed)
    recent = np.asarray(recent, dtype=np.float32)
    token_array = np.asarray(tokens, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    if len(recent) != len(target) or len(token_array) != len(target):
        raise ValueError("training arrays have inconsistent lengths")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=float(learning_rate))
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(0)
    final_loss = float("nan")
    model.train()
    for _ in range(int(epochs)):
        permutation = torch.randperm(len(recent), generator=generator).numpy()
        losses = []
        for start in range(0, len(recent), int(batch_size)):
            index = permutation[start : start + int(batch_size)]
            recent_batch = torch.as_tensor(recent[index], dtype=torch.float32, device=device)
            token_batch = torch.as_tensor(token_array[index], dtype=torch.float32, device=device)
            target_batch = torch.as_tensor(target[index], dtype=torch.float32, device=device)
            prediction = model(recent_batch, token_batch)
            if model.route in {"MQ", "v2"}:
                loss = multi_quantile_pinball(prediction, target_batch, QUANTILES)
            else:
                loss = pinball_loss(prediction, target_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        final_loss = float(np.mean(losses))
    return {
        "route": model.route,
        "seed": int(seed),
        "device": str(device),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "samples": int(len(recent)),
        "quantiles": list(QUANTILES) if model.route in {"MQ", "v2"} else [PINBALL_QUANTILE],
        "final_loss": final_loss,
    }


def predict_mq_series(
    model: PACEV2Envelope,
    y: np.ndarray,
    layout: str = "paper",
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run strictly causal chunked inference over ``y[time, channel]``.

    Returns ``(envelopes, info)`` where ``envelopes`` has shape
    ``[time, channel, 3]`` for ``route in {'MQ', 'v2'}`` (quantiles
    0.90, 0.95, 0.99) and ``info['score']`` is the reduced top-25% channel
    excess score above the ``q0.99`` upper envelope.
    """

    values = np.asarray(y, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("y must have shape [time, channel]")
    total, channels = values.shape
    multi = model.route in {"MQ", "v2"}
    prediction = np.full(
        (total, channels, 3) if multi else (total, channels),
        np.nan,
        dtype=np.float64,
    )
    gamma = np.full((total, channels), np.nan, dtype=np.float32)
    windows = sliding_window_view(values, QUERY_LENGTH, axis=0)
    cache: dict[int, tuple[tuple[np.ndarray, np.ndarray], np.ndarray]] = {}
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        for start in range(QUERY_LENGTH, total, PREDICTION_CHUNK):
            stop = min(start + PREDICTION_CHUNK, total)
            recent_rows, token_rows, anchors = [], [], []
            for time_index in range(start, stop):
                anchor_point = max((time_index // REFRESH_STRIDE) * REFRESH_STRIDE, QUERY_LENGTH)
                if anchor_point not in cache:
                    cache[anchor_point] = (
                        build_anchor(values, anchor_point),
                        build_memory_tokens(values, anchor_point, layout),
                    )
                (median, scale), memory = cache[anchor_point]
                recent, tokens = standardize_recent_and_tokens(
                    windows[time_index - QUERY_LENGTH].copy(), memory, median, scale
                )
                recent_rows.append(recent)
                token_rows.append(tokens.transpose(1, 0, 2))
                anchors.append((median, scale))
            recent_tensor = torch.as_tensor(
                np.concatenate(recent_rows).astype(np.float32), device=device
            )
            token_tensor = torch.as_tensor(
                np.concatenate(token_rows).astype(np.float32), device=device
            )
            with torch.no_grad():
                standardized, diagnostics = model(
                    recent_tensor, token_tensor, return_diagnostics=True
                )
            if multi:
                standardized_array = standardized.detach().cpu().numpy().reshape(stop - start, channels, 3)
                for row, (median, scale) in enumerate(anchors):
                    prediction[start + row] = median[:, None] + scale[:, None] * standardized_array[row]
            else:
                standardized_array = standardized.detach().cpu().numpy().reshape(stop - start, channels)
                for row, (median, scale) in enumerate(anchors):
                    prediction[start + row] = median + scale * standardized_array[row]
            gamma[start:stop] = diagnostics["memory_confidence"].detach().cpu().numpy().reshape(
                stop - start, channels
            )
    finally:
        if was_training:
            model.train()
    upper = prediction[:, :, 2] if multi else prediction
    excess = values - upper
    score = topq_mean(excess)
    return prediction, {"gamma": gamma, "excess": excess, "score": score}
