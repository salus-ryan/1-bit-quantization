from __future__ import annotations

import numpy as np
from typing import Tuple

Array = np.ndarray


def sign_to_bit(A: Array) -> Array:
    """Map signs in {+1,-1,0} to bits {1,0,0}. Returns uint8 array of {0,1}."""
    A = np.asarray(A)
    return (A > 0).astype(np.uint8)


def gemm_1bit_xnor(A_bits: Array, B_bits: Array, alpha_out: Array | float | None = None) -> Array:
    """Reference 1b x 1b GEMM via XNOR+popcnt.
    - A_bits: (M, K) uint8 {0,1} activations bitplane
    - B_bits: (K, N) uint8 {0,1} weight sign bitplane (0 means -1, 1 means +1)
    - alpha_out: optional per-output-channel rescale, shape (N,) or scalar

    Returns: C in float32, shape (M, N), where logical dot uses {+1,-1} mapping.
    Mapping: bit 1 -> +1, bit 0 -> -1.
    dot = (2*popcnt(xnor) - K), then rescale by alpha_out if provided.
    """
    A_bits = np.asarray(A_bits, dtype=np.uint8)
    B_bits = np.asarray(B_bits, dtype=np.uint8)
    assert A_bits.ndim == 2 and B_bits.ndim == 2
    M, K = A_bits.shape
    K2, N = B_bits.shape
    assert K == K2

    # Compute XNOR = not xor
    # We can use broadcasting with einsum-like matmul over bits by expanding K axis.
    # But computing full (M,K,N) is heavy; instead do blockwise accumulation.
    # Reference simple implementation:
    C = np.zeros((M, N), dtype=np.int32)
    # Process in chunks along K for cache friendliness
    CH = 256
    for s in range(0, K, CH):
        e = min(s + CH, K)
        Ablk = A_bits[:, s:e].astype(np.uint8)
        Bblk = B_bits[s:e, :].astype(np.uint8)
        # Compute matches via Ablk @ (1 - Bblk) and mismatch via xor, but easiest is:
        # For each k, contribution to (i,j) is 1 if bits equal, else 0.
        # Use matrix multiply in int32 on {0,1} after mapping equalities.
        # equality matrix E = 1 - xor
        # xor via (a^b) = a + b - 2ab for bits
        # So equal = 1 - (a + b - 2ab) = 1 - a - b + 2ab
        # Sum over k then accumulate.
        AB = Ablk @ Bblk  # (M, N) counts of (a=1,b=1)
        asum = Ablk.sum(axis=1, keepdims=True)  # (M,1)
        bsum = Bblk.sum(axis=0, keepdims=True)  # (1,N)
        equal = (2 * AB - asum - bsum + (e - s))  # since sum over k of 1 gives (e-s)
        C += equal.astype(np.int32)
    # Now equal counts are popcnt(xnor). Map to {-1,+1}: dot = 2*equal - K
    C = (2 * C - K).astype(np.float32)
    if alpha_out is not None:
        alpha = np.asarray(alpha_out, dtype=np.float32)
        if alpha.ndim == 0:
            C = C * float(alpha)
        else:
            C = C * alpha.reshape(1, -1)
    return C


def gemm_bitserial_acts(A_bits_list: Tuple[Array, ...], B_bits: Array, scales: Array | float,
                         bit_weights: Tuple[int, ...] | None = None,
                         alpha_out: Array | float | None = None) -> Array:
    """2–4b activations (bit-serial) x 1b weights.
    - A_bits_list: tuple of L bitplanes (M, K) uint8 {0,1}, L = activation bits
    - bit_weights: per-bit significance (e.g., (1,2,4,8)); default = 2**np.arange(L)
    - B_bits: (K, N) uint8 {0,1}
    - scales: per-token or scalar activation scale; broadcast to (M,1)
    - alpha_out: per-output-channel or scalar weight scale

    Returns float32 (M, N).
    """
    L = len(A_bits_list)
    if bit_weights is None:
        bit_weights = tuple(int(1 << i) for i in range(L))
    C = np.zeros((A_bits_list[0].shape[0], B_bits.shape[1]), dtype=np.float32)
    for i, w in enumerate(bit_weights):
        Ci = gemm_1bit_xnor(A_bits_list[i], B_bits)
        C += (float(w) * Ci)
    # Apply activation scale
    s = np.asarray(scales, dtype=np.float32)
    if s.ndim == 0:
        C = C * float(s)
    else:
        C = C * s.reshape(-1, 1)
    # Apply weight alpha
    if alpha_out is not None:
        a = np.asarray(alpha_out, dtype=np.float32)
        if a.ndim == 0:
            C = C * float(a)
        else:
            C = C * a.reshape(1, -1)
    return C
