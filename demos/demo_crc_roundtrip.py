from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from n_dot_braille_moment_encoding_python_reference_skeleton import BitOrder, Framing
from braille_quant.pack.weights import pack_signs, pack_alpha_fp16, unpack_signs, unpack_alpha_fp16
from braille_quant.utils.crc import crc16_ccitt


def main():
    rng = np.random.default_rng(0)
    K, N = 256, 128
    S = np.sign(rng.standard_normal((K, N)).astype(np.float32)).astype(np.int8)
    alpha = np.abs(rng.standard_normal((N,)).astype(np.float32)) + 0.1
    order = BitOrder(pi=tuple(range(8)))

    cells_s, Ls = pack_signs(S, order)
    cells_a, La = pack_alpha_fp16(alpha, order)

    crc = crc16_ccitt(cells_s.tobytes())
    crc = crc16_ccitt(cells_a.tobytes(), init=crc)

    framing = Framing(n=8, d=N, scale=1.0, payload_kind=0, version=1, group_size=128, mk=2, crc16=int(crc))
    meta = dict(n=order.n, framing=dict(crc16=framing.crc16, n=framing.n))

    # Verify unpack equality
    S_rt = unpack_signs(cells_s, order, length=K * N).reshape(K, N)
    a_rt = unpack_alpha_fp16(cells_a, order, count=N)

    assert S_rt.shape == S.shape and np.all(S_rt == S)
    assert a_rt.shape == alpha.shape and np.allclose(a_rt, alpha, atol=1e-3)

    # Verify CRC recompute matches
    crc2 = crc16_ccitt(cells_s.tobytes())
    crc2 = crc16_ccitt(cells_a.tobytes(), init=crc2)
    assert crc2 == framing.crc16, f"CRC mismatch: {crc2} vs {framing.crc16}"

    print("CRC round-trip demo: OK")


if __name__ == "__main__":
    main()
