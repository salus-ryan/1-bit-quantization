from __future__ import annotations

import argparse
import re
import json
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import torch
    from transformers import AutoModelForCausalLM
except Exception as e:  # pragma: no cover
    torch = None
    AutoModelForCausalLM = None

from n_dot_braille_moment_encoding_python_reference_skeleton import BitOrder, Framing
from braille_quant.quant.ptq import PTQConfig, ptq_groupwise_sign_alpha
from braille_quant.pack.weights import pack_signs, pack_alpha_fp16
from braille_quant.io.hf import iter_linear_weights
from braille_quant.utils.crc import crc16_ccitt


def save_layer(outdir: Path, name: str, S: np.ndarray, alpha_out: np.ndarray,
               order: BitOrder, framing: Framing):
    outdir.mkdir(parents=True, exist_ok=True)
    # Pack sign plane (K,N)
    cells_signs, Ls = pack_signs(S, order)
    np.save(outdir / f"{name}.signs.npy", cells_signs)
    # Pack alpha per-output-channel as fp16
    cells_alpha, La = pack_alpha_fp16(alpha_out, order)
    np.save(outdir / f"{name}.alpha_fp16.npy", cells_alpha)
    # Compute CRC16 over payloads (concatenate raw bytes of both arrays)
    crc = crc16_ccitt(cells_signs.tobytes())
    crc = crc16_ccitt(cells_alpha.tobytes(), init=crc)
    framing.crc16 = int(crc)
    # Metadata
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


def run(model_id: str, outdir: str, group_size: int, ncell: int, device: str,
        exclude_regex: Optional[str] = None):
    if torch is None or AutoModelForCausalLM is None:
        raise SystemExit("Please install torch and transformers (see requirements-optional.txt)")
    dev = torch.device(device)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, device_map=None)
    model.to(dev)
    model.eval()

    order = BitOrder(pi=tuple(range(ncell)))

    manifest = {
        "model_id": model_id,
        "group_size": group_size,
        "n": ncell,
        "layers": [],
    }
    outdir_path = Path(outdir)
    outdir_path.mkdir(parents=True, exist_ok=True)

    # Iterate linear weights
    rx = re.compile(exclude_regex) if exclude_regex else None
    for name, Wt in iter_linear_weights(model, include_bias=False):
        if rx and rx.search(name):
            print(f"[exclude] {name} matches {exclude_regex}")
            continue
        # Wt shape (out, in); convert to numpy on CPU
        W = Wt.detach().to("cpu").float().numpy()  # (out, in)
        # Transpose to (K,N) = (in, out) so N=out-channels grouped
        W_kn = W.T  # (K, N)
        K, N = W_kn.shape
        if N % group_size != 0:
            # Skip layers that don't divide evenly for now
            print(f"[skip] {name}: out-channels {N} not divisible by group_size {group_size}")
            continue
        cfg = PTQConfig(group_size=group_size, axis=1, ternary=False, scale_format="fp16")
        res = ptq_groupwise_sign_alpha(W_kn, cfg)
        S = res.signs  # (K,N) {+1,-1}
        alpha = res.alpha  # (K,N) broadcastable
        # Per-output-channel scale: mean along K
        alpha_out = alpha.mean(axis=0).astype(np.float32)  # (N,)

        framing = Framing(n=ncell, d=int(N), scale=1.0, payload_kind=0, version=1,
                          group_size=group_size, mk=2, crc16=0)
        save_layer(Path(outdir), name, S, alpha_out, order, framing)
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
    ap = argparse.ArgumentParser(description="Quantize HF model linear layers to Braille tokens (1-bit)")
    ap.add_argument("--model", required=True, help="HF model id or local path")
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--n", type=int, default=8, help="n-dot cell size")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--exclude-regex", default=None, help="Regex to exclude layer names from quantization")
    args = ap.parse_args()

    run(args.model, args.outdir, args.group_size, args.n, args.device, args.exclude_regex)
