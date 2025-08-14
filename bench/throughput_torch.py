from __future__ import annotations

import time
import numpy as np

try:
    import torch
except Exception:
    torch = None

from braille_quant.kernels.xnor_torch import gemm_1bit_sign_torch


def bench_once(M: int, K: int, N: int, iters: int = 20, device: str = "cpu"):
    if torch is None:
        raise SystemExit("Install torch to run this benchmark")
    dev = torch.device(device)
    rng = np.random.default_rng(123)
    A = np.sign(rng.standard_normal((M, K)).astype(np.float32)).astype(np.int8)
    B = np.sign(rng.standard_normal((K, N)).astype(np.float32)).astype(np.int8)
    alpha = np.abs(rng.standard_normal((N,)).astype(np.float32)) + 0.1

    A_t = torch.from_numpy(A).to(dev)
    B_t = torch.from_numpy(B).to(dev)
    alpha_t = torch.from_numpy(alpha).to(dev)

    # Warm-up
    gemm_1bit_sign_torch(A_t, B_t, alpha_t)
    (A_t.to(torch.float32) @ B_t.to(torch.float32))

    # Time sign-domain matmul
    t0 = time.perf_counter()
    for _ in range(iters):
        torch.cuda.synchronize() if dev.type == "cuda" else None
        gemm_1bit_sign_torch(A_t, B_t, alpha_t)
    torch.cuda.synchronize() if dev.type == "cuda" else None
    t1 = time.perf_counter()

    # Time float32 matmul for reference
    Af = A_t.to(torch.float32)
    Bf = B_t.to(torch.float32)
    t2 = time.perf_counter()
    for _ in range(iters):
        torch.cuda.synchronize() if dev.type == "cuda" else None
        Af @ Bf
    torch.cuda.synchronize() if dev.type == "cuda" else None
    t3 = time.perf_counter()

    x_ms = (t1 - t0) * 1e3 / iters
    f_ms = (t3 - t2) * 1e3 / iters
    return x_ms, f_ms


def main():
    sizes = [
        (8, 768, 256),
        (16, 1024, 1024),
        (32, 2048, 4096),
    ]
    device = "cuda" if (torch and torch.cuda.is_available()) else "cpu"
    for M, K, N in sizes:
        x_ms, f_ms = bench_once(M, K, N, iters=20, device=device)
        print(f"[{device}] M={M} K={K} N={N}: sign {x_ms:.3f} ms, f32 {f_ms:.3f} ms, speedup x{f_ms/max(x_ms,1e-9):.2f}")


if __name__ == "__main__":
    main()
