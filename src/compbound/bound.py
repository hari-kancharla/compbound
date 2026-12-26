"""Bound the output difference with intervals."""

from __future__ import annotations

import logging

import numpy as np
import torch
from torch import nn

from .box import Box
from .layers import read_layers

log = logging.getLogger("compbound")

State = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # lo, hi, err, diff

U = 2.0**-24
TINY = 2.0**-149  # underflow allowance
PAD = 1 + 1e-9


def MaxBound(model: nn.Module, cl_model: object, X: Box, config: dict | None = None) -> float:
    """Bound the absolute output difference over X."""
    cfg = {"relu_clamp": True, **(config or {})}
    if set(cfg) != {"relu_clamp"}:
        raise ValueError(f"unknown config keys in {sorted(cfg)}")
    if getattr(cl_model, "_orig_mod", None) is not model:
        raise ValueError("cl_model has to be torch.compile(model), for this same model")
    _check_float_settings()

    lo, hi = X.lower.double().numpy(), X.upper.double().numpy()
    state = (lo, hi, np.zeros_like(lo), np.zeros_like(lo))

    for i, layer in enumerate(read_layers(model)):
        if layer == "relu":
            state = _relu(state, cfg["relu_clamp"])
        else:
            features = state[0].shape[-1]
            if layer.in_features != features:
                raise ValueError(f"X has {features} features, layer {i} wants {layer.in_features}")
            w = layer.weight.detach().double().numpy()
            b = np.zeros(layer.out_features) if layer.bias is None else layer.bias.detach().double().numpy()
            state = _linear(state, w, b)
        log.info("layer %d: difference <= %.2e", i, state[3].max())
    return float(state[3].max())


def _linear(state: State, w: np.ndarray, b: np.ndarray) -> State:
    lo, hi, err, diff = state
    n = w.shape[1] + 1
    if n > 1_000_000:
        raise ValueError("layer too wide for this bound")
    gamma = n * U / (1 - n * U)
    a = np.abs(w)

    size = (np.maximum(np.abs(lo), np.abs(hi)) + err) @ a.T + np.abs(b)
    if not size.max() <= 1e38:  # also rejects NaN
        raise ValueError("this box can overflow float32, or the weights aren't finite")
    rounding = (gamma * size + n * TINY) * PAD

    pos, neg = np.maximum(w, 0), np.minimum(w, 0)
    slack = 1e-9 * size
    new_lo = lo @ pos.T + hi @ neg.T + b - slack
    new_hi = hi @ pos.T + lo @ neg.T + b + slack
    new_err = (err @ a.T + rounding) * PAD
    new_diff = (diff @ a.T + 2 * rounding) * PAD
    return new_lo, new_hi, new_err, new_diff


def _relu(state: State, clamp: bool) -> State:
    lo, hi, err, diff = state
    if clamp:
        # cap is zero for inactive neurons
        cap = np.maximum(hi + err, 0) * PAD
        err, diff = np.minimum(err, cap), np.minimum(diff, cap)
    return np.maximum(lo, 0), np.maximum(hi, 0), err, diff


def _check_float_settings() -> None:
    if torch.tensor(1e-40) * 1.0 == 0:
        raise ValueError("flush-to-zero is on, see torch.set_flush_denormal")
    onednn = torch.backends.mkldnn.matmul.fp32_precision
    if torch.get_float32_matmul_precision() != "highest" or onednn not in ("none", "ieee"):
        raise ValueError("float32 matmul is set to a reduced precision")
