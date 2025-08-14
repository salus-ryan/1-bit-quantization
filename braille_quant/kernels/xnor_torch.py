from __future__ import annotations

"""
Torch sign-domain 1-bit GEMM that runs on CPU or CUDA using pure torch ops.
This is an immediate, correct GPU-capable path while Triton kernels are pending.

Inputs are sign tensors with values in {-1, +1}:
  A_sign: torch.int8/float32 of shape (M, K)
  B_sign: torch.int8/float32 of shape (K, N)
Optional per-output-channel alpha_out rescales columns of the result.
"""

from typing import Optional
import torch


def gemm_1bit_sign_torch(A_sign: torch.Tensor, B_sign: torch.Tensor, alpha_out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Compute Y = (A_sign @ B_sign) with sign inputs in {-1,+1}, optionally column-scaled by alpha_out.

    Args:
      A_sign: (M, K) torch tensor with values in {-1,+1} (int8 or float32/16)
      B_sign: (K, N) torch tensor with values in {-1,+1}
      alpha_out: optional (N,) float tensor
    Returns:
      Y: (M, N) float32 tensor
    """
    # Cast to float for matmul on GPU/CPU
    if A_sign.dtype != torch.float32:
        A = A_sign.to(torch.float32)
    else:
        A = A_sign
    if B_sign.dtype != torch.float32:
        B = B_sign.to(torch.float32)
    else:
        B = B_sign
    Y = A @ B  # (M, N)
    if alpha_out is not None:
        Y = Y * alpha_out.reshape(1, -1).to(Y.dtype).to(Y.device)
    return Y
