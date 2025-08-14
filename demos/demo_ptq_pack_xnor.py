from __future__ import annotations

import numpy as np

from n_dot_braille_moment_encoding_python_reference_skeleton import BitOrder
from braille_quant.quant.ptq import PTQConfig, ptq_groupwise_sign_alpha
from braille_quant.kernels.xnor import sign_to_bit, gemm_1bit_xnor
from braille_quant.pack.weights import pack_signs, unpack_signs, pack_alpha_fp16, unpack_alpha_fp16


def main():
    rng = np.random.default_rng(0)

    # Linear dimensions: A(M,K) @ W(K,N)
    M, K, N = 8, 768, 256
    group_size = 128  # divides N

    # Random weights and activations
    W = rng.standard_normal((K, N)).astype(np.float32)
    A = rng.standard_normal((M, K)).astype(np.float32)

    # 1) PTQ: groupwise sign + alpha on weights grouped over N (axis=1)
    cfg = PTQConfig(group_size=group_size, axis=1, ternary=False, scale_format="fp16")
    res = ptq_groupwise_sign_alpha(W, cfg)
    S = res.signs  # (K,N) in {+1,-1}
    alpha = res.alpha  # (K,N) broadcastable per-group

    # Per-output-channel alpha: average along K for demonstration (common choice)
    # Here alpha already broadcastable; produce alpha_out(N,)
    # Compute mean scale per column
    alpha_out = alpha.mean(axis=0)

    # 2) Build 1-bit bitplanes for kernel
    B_bits = sign_to_bit(S)  # (K,N) uint8 {0,1}
    A_bits = sign_to_bit(np.sign(A))  # (M,K)

    # 3) XNOR GEMM
    C_xnor = gemm_1bit_xnor(A_bits, B_bits, alpha_out=alpha_out)

    # Reference signed matmul with {+1,-1}
    C_ref = (np.sign(A).astype(np.float32) @ S.astype(np.float32)) * alpha_out.reshape(1, -1)

    err = np.max(np.abs(C_xnor - C_ref))
    print(f"XNOR vs sign-matmul max abs err: {err:.6f}")

    # 4) Pack signs and alpha into n-dot cells and round-trip
    order = BitOrder(pi=tuple(range(8)))  # n=8 identity ordering

    cells_signs, Ls = pack_signs(S, order)
    # length in elements equals K*N for sign bits
    S_rt = unpack_signs(cells_signs, order, length=K * N).reshape(K, N)

    cells_alpha, La = pack_alpha_fp16(alpha_out, order)
    alpha_rt = unpack_alpha_fp16(cells_alpha, order, count=N)

    # Round-trip checks
    ok_signs = np.array_equal(S_rt, np.where(S > 0, 1, -1).astype(np.int8))
    max_rel_alpha = float(np.max(np.abs(alpha_rt.astype(np.float32) - alpha_out) / (np.maximum(1e-6, np.abs(alpha_out)))))

    print(f"Signs round-trip ok: {ok_signs}")
    print(f"Alpha fp16 pack/unpack max rel error: {max_rel_alpha:.6e}")

    # Sanity assertion thresholds
    assert err < 1e-6
    assert ok_signs
    assert max_rel_alpha < 1e-3

    print("Demo completed successfully.")


if __name__ == "__main__":
    main()
