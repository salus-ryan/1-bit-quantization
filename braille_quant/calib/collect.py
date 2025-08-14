from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any

Array = np.ndarray


def _reshape_groups(W: Array, group_size: int, axis: int) -> Tuple[Array, Tuple[int, ...]]:
    W = np.asarray(W)
    if axis < 0:
        axis += W.ndim
    n = W.shape[axis]
    assert group_size > 0 and n % group_size == 0, "group_size must divide axis length"
    G = n // group_size
    new_shape = W.shape[:axis] + (G, group_size) + W.shape[axis+1:]
    return W.reshape(new_shape), W.shape


def _restore_shape(X: Array, orig_shape: Tuple[int, ...], axis: int) -> Array:
    if axis < 0:
        axis += len(orig_shape)
    shape = list(X.shape)
    merged = shape[:axis] + [orig_shape[axis]] + shape[axis+2:]
    return X.reshape(merged)


@dataclass
class CalibConfig:
    group_size: int = 128
    axis: int = 0


@dataclass
class CalibStats:
    mu: Array       # per-group mean, broadcastable to W
    sigma: Array    # per-group std, broadcastable to W
    alpha: Array    # per-group scale (mean abs)
    meta: Dict[str, Any]


def collect_group_stats(W: Array, cfg: CalibConfig) -> CalibStats:
    W = np.asarray(W, dtype=np.float32)
    Wg, orig = _reshape_groups(W, cfg.group_size, cfg.axis)
    g_axis = cfg.axis + 1

    mu = Wg.mean(axis=g_axis, keepdims=True)
    var = ((Wg - mu) ** 2).mean(axis=g_axis, keepdims=True)
    sigma = np.sqrt(np.maximum(var, 0.0))
    alpha = np.abs(Wg).mean(axis=g_axis, keepdims=True)

    mu_r = _restore_shape(mu.squeeze(g_axis), orig, cfg.axis).astype(np.float32)
    sigma_r = _restore_shape(sigma.squeeze(g_axis), orig, cfg.axis).astype(np.float32)
    alpha_r = _restore_shape(alpha.squeeze(g_axis), orig, cfg.axis).astype(np.float32)

    meta = dict(group_size=cfg.group_size, axis=cfg.axis)
    return CalibStats(mu=mu_r, sigma=sigma_r, alpha=alpha_r, meta=meta)
