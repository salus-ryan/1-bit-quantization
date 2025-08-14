from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Tuple

Array = np.ndarray


def eigh_floor(Sigma: Array, eps: float = 1e-8) -> Tuple[Array, Array]:
    """Stable symmetric eigendecomposition with eigenvalue floor.
    Returns (U, s) such that Sigma ≈ U @ diag(s) @ U.T, s>=eps.
    """
    Sigma = np.asarray(Sigma, dtype=np.float64)
    # Symmetrize for safety
    Sigma = 0.5 * (Sigma + Sigma.T)
    s, U = np.linalg.eigh(Sigma)
    s = np.maximum(s, float(eps))
    return U, s


def cov_sqrt(Sigma: Array, eps: float = 1e-8) -> Array:
    """Compute stable Σ^{1/2}."""
    U, s = eigh_floor(Sigma, eps=eps)
    return (U * np.sqrt(s)) @ U.T


def cov_inv_sqrt(Sigma: Array, eps: float = 1e-8) -> Array:
    """Compute stable Σ^{-1/2}."""
    U, s = eigh_floor(Sigma, eps=eps)
    return (U * (1.0 / np.sqrt(s))) @ U.T


@dataclass
class ReversibleOp:
    """Lightweight reversible ops, applied to vectors or batches.
    Provides Displace (mu), Squeeze (scale), Rotate (U orthogonal).
    """
    mu: Array | None = None      # (d,)
    scale: Array | float | None = None  # (d,) or scalar
    U: Array | None = None       # (d, d) orthogonal/rotation

    def apply(self, X: Array) -> Array:
        Y = np.asarray(X, dtype=np.float64)
        if self.mu is not None:
            Y = Y - self.mu
        if self.U is not None:
            Y = Y @ np.asarray(self.U, dtype=np.float64)
        if self.scale is not None:
            s = np.asarray(self.scale, dtype=np.float64)
            if s.ndim == 0:
                Y = Y * float(s)
            else:
                Y = Y * s
        return Y

    def invert(self, X: Array) -> Array:
        Y = np.asarray(X, dtype=np.float64)
        if self.scale is not None:
            s = np.asarray(self.scale, dtype=np.float64)
            if s.ndim == 0:
                Y = Y / float(s)
            else:
                Y = Y / s
        if self.U is not None:
            Y = Y @ np.asarray(self.U, dtype=np.float64).T
        if self.mu is not None:
            Y = Y + self.mu
        return Y
