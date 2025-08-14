from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any

Array = np.ndarray


def _reshape_groups(W: Array, group_size: int, axis: int) -> Tuple[Array, Tuple[int, ...]]:
    """Reshape weight tensor so that grouping dimension is split into (G, g).
    Returns (Wg, orig_shape) where Wg has shape (..., G, g, ...)."""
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
    # Merge (G, g) back to n
    shape = list(X.shape)
    merged = shape[:axis] + [orig_shape[axis]] + shape[axis+2:]
    return X.reshape(merged)


@dataclass
class PTQConfig:
    group_size: int = 128
    axis: int = 0  # grouping dimension, e.g., out-channels
    ternary: bool = False
    k_sigma: float = 0.7  # threshold multiplier if ternary
    scale_format: str = "fp16"  # metadata only; packing decides actual format


@dataclass
class PTQResult:
    signs: Array          # int8 {+1,-1,0 if ternary}
    alpha: Array          # per-group scale, float32
    tau: Optional[Array]  # per-group threshold for ternary
    meta: Dict[str, Any]


def ptq_groupwise_sign_alpha(W: Array, cfg: PTQConfig) -> PTQResult:
    """Compute groupwise 1-bit (or ternary) quantization.
    - alpha = mean(|W|) per group (L2-opt under sign model)
    - sign = sign(W) in {+1,-1}; if ternary: zero out |W| < tau, where tau = k*σ per group
    Returns PTQResult with shapes compatible with W.
    """
    W = np.asarray(W, dtype=np.float32)
    Wg, orig_shape = _reshape_groups(W, cfg.group_size, cfg.axis)

    # Move group axis to a convenient position (merge all other dims)
    axes = list(range(Wg.ndim))
    G_axis = cfg.axis
    g_axis = cfg.axis + 1
    # Compute stats per-group
    absW = np.abs(Wg)
    alpha = absW.mean(axis=g_axis, keepdims=True).astype(np.float32)

    if cfg.ternary:
        # per-group sigma
        mu = Wg.mean(axis=g_axis, keepdims=True)
        sigma = np.sqrt(np.maximum(((Wg - mu) ** 2).mean(axis=g_axis, keepdims=True), 0.0))
        tau = cfg.k_sigma * sigma
        S = np.sign(Wg)
        mask = (absW < tau)
        S = S * (~mask)
        tau_out = tau.squeeze(g_axis).astype(np.float32)
    else:
        S = np.sign(Wg)
        tau_out = None

    # Restore sign tensor shape to original
    S_restored = _restore_shape(S, orig_shape, cfg.axis).astype(np.int8)
    # Expand alpha across group elements, then restore to original shape
    alpha_expanded = np.repeat(alpha, cfg.group_size, axis=g_axis)
    alpha_restored = _restore_shape(alpha_expanded, orig_shape, cfg.axis).astype(np.float32)

    meta = dict(group_size=cfg.group_size, axis=cfg.axis, ternary=cfg.ternary,
                k_sigma=cfg.k_sigma, scale_format=cfg.scale_format)

    return PTQResult(signs=S_restored, alpha=alpha_restored, tau=tau_out, meta=meta)


def dequantize_sign_alpha(S: Array, alpha: Array) -> Array:
    """Dequantize 1-bit sign + scale to float32 weights."""
    return (np.asarray(S, dtype=np.float32) * np.asarray(alpha, dtype=np.float32))
