from __future__ import annotations

"""
Triton-based XNOR+popcount GEMM (scaffold).
Provides a callable that falls back to a NotImplementedError if Triton is unavailable.
"""

from typing import Optional

try:  # pragma: no cover
    import triton
    import triton.language as tl
    _TRITON_OK = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _TRITON_OK = False


def available() -> bool:
    return _TRITON_OK


def gemm_1bit_xnor_triton(A_bits, B_bits, alpha_out=None):
    """Placeholder Triton kernel call.
    A_bits: torch.uint32 packed bits (M, K//32)
    B_bits: torch.uint32 packed bits (K, N//32)
    alpha_out: torch.float32 (N,) or None
    Returns torch.float32 (M, N)
    """
    if not _TRITON_OK:
        raise NotImplementedError("Triton is not available. Install 'triton' to enable GPU kernels.")
    # TODO: Implement real Triton kernel
    raise NotImplementedError("Triton XNOR kernel not yet implemented.")
