from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from n_dot_braille_moment_encoding_python_reference_skeleton import BitOrder, Framing
from braille_quant.io.gguf import iter_weight_matrices, available as gguf_available
from braille_quant.quant.ptq import PTQConfig, ptq_groupwise_sign_alpha
from braille_quant.pack.weights import pack_signs, pack_alpha_fp16
from braille_quant.utils.crc import crc16_ccitt


def save_layer(outdir: Path, name: str, S: np.ndarray, alpha_out: np.ndarray, order: BitOrder, framing: Framing):
    outdir.mkdir(parents=True, exist_ok=True)
    cells_signs, Ls = pack_signs(S, order)
    np.save(outdir / f"{name}.signs.npy", cells_signs)
    cells_alpha, La = pack_alpha_fp16(alpha_out, order)
    np.save(outdir / f"{name}.alpha_fp16.npy", cells_alpha)
    crc = crc16_ccitt(cells_signs.tobytes())
    crc = crc16_ccitt(cells_alpha.tobytes(), init=crc)
    framing.crc16 = int(crc)
    meta = dict(
        name=name,
        shape=S.shape,
        n=order.n,
        framing=dict(
            version=framing.version,
            n=framing.n,
            d=framing.d,
            payload_kind=framing.payload_kind,
            group_size=framing.group_size,
            mk=framing.mk,
            scale=float(framing.scale),
            crc16=framing.crc16,
            header_bits=framing.header_bits(),
        ),
        cells=dict(signs_L=int(Ls), alpha_L=int(La)),
    )
    with open(outdir / f"{name}.meta.json", "w") as f:
        json.dump(meta, f)


def run(gguf_path: str, outdir: str, group_size: int, ncell: int):
    if not gguf_available():
        raise SystemExit("Please install 'gguf' to read GGUF files (pip install gguf)")
    order = BitOrder(pi=tuple(range(ncell)))
    manifest = {
        "gguf": gguf_path,
        "group_size": group_size,
        "n": ncell,
        "layers": [],
    }
    outdir_path = Path(outdir)
    outdir_path.mkdir(parents=True, exist_ok=True)

    for name, W in iter_weight_matrices(gguf_path):
        # Expect (out, in). Convert to (K,N) = (in,out)
        W_kn = W.T.astype(np.float32, copy=False)
        K, N = W_kn.shape
        if N % group_size != 0:
            print(f"[skip] {name}: out-channels {N} not divisible by group_size {group_size}")
            continue
        cfg = PTQConfig(group_size=group_size, axis=1, ternary=False, scale_format="fp16")
        res = ptq_groupwise_sign_alpha(W_kn, cfg)
        S = res.signs
        alpha = res.alpha
        alpha_out = alpha.mean(axis=0).astype(np.float32)
        framing = Framing(n=ncell, d=int(N), scale=1.0, payload_kind=0, version=1,
                          group_size=group_size, mk=2, crc16=0)
        save_layer(outdir_path, name, S, alpha_out, order, framing)
        manifest["layers"].append({
            "name": name,
            "files": {
                "signs": f"{name}.signs.npy",
                "alpha": f"{name}.alpha_fp16.npy",
                "meta": f"{name}.meta.json",
            },
            "shape": [int(K), int(N)],
        })
        print(f"[saved] {name}: K={K} N={N} groups={N//group_size}")

    with open(outdir_path / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Quantize GGUF model tensors to Braille tokens (1-bit)")
    ap.add_argument("--gguf", required=True, help="Path to GGUF file")
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--n", type=int, default=8, help="n-dot cell size")
    args = ap.parse_args()

    run(args.gguf, args.outdir, args.group_size, args.n)
