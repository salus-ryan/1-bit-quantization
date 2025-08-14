from __future__ import annotations

import time
import numpy as np
from braille_quant.kernels.xnor import sign_to_bit, gemm_1bit_xnor


def bench_once(M: int, K: int, N: int, iters: int = 20):
    rng = np.random.default_rng(123)
    A = rng.standard_normal((M, K)).astype(np.float32)
    S = np.sign(rng.standard_normal((K, N)).astype(np.float32)).astype(np.int8)
    alpha = np.abs(rng.standard_normal((N,)).astype(np.float32)) + 0.1

    A_bits = sign_to_bit(np.sign(A))
    B_bits = sign_to_bit(S)

    # Warm-up
    gemm_1bit_xnor(A_bits, B_bits, alpha_out=alpha)
    (A @ (S.astype(np.float32)))

    # Time XNOR
    t0 = time.perf_counter()
    for _ in range(iters):
        gemm_1bit_xnor(A_bits, B_bits, alpha_out=alpha)
    t1 = time.perf_counter()

    # Time float matmul with signed weights
    t2 = time.perf_counter()
    for _ in range(iters):
        (A @ (S.astype(np.float32))) * alpha.reshape(1, -1)
    t3 = time.perf_counter()

    xnor_ms = (t1 - t0) * 1e3 / iters
    f32_ms = (t3 - t2) * 1e3 / iters
    return xnor_ms, f32_ms


def main():
    sizes = [
        (8, 768, 256),
        (16, 1024, 1024),
        (32, 2048, 4096),
    ]
    for M, K, N in sizes:
        x_ms, f_ms = bench_once(M, K, N, iters=10)
        print(f"M={M} K={K} N={N}: XNOR {x_ms:.3f} ms, f32 {f_ms:.3f} ms, speedup x{f_ms/max(x_ms,1e-9):.2f}")


if __name__ == "__main__":
    main()
