from __future__ import annotations

from pathlib import Path
from typing import Optional

import json
import numpy as np

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = object  # type: ignore

from braille_quant.pack.weights import unpack_signs, unpack_alpha_fp16
from braille_quant.utils.crc import crc16_ccitt
from n_dot_braille_moment_encoding_python_reference_skeleton import BitOrder, Framing


class QuantLinearBraille(nn.Module):  # type: ignore[misc]
    """Minimal quantized Linear using Braille tokens.

    Loads packed sign bitplanes and per-output alpha, reconstructs float weights W≈S*diag(alpha),
    then performs x @ W (+ bias if provided separately).
    This is correctness-first; not memory/throughput optimized.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False,
                 layer_dir: Optional[Path] = None):
        if torch is None:  # pragma: no cover
            raise ImportError("PyTorch required for QuantLinearBraille")
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.register_buffer("weight", torch.empty(in_features, out_features))
        if layer_dir is not None:
            self.load_from_dir(Path(layer_dir))

    def load_from_dir(self, layer_dir: Path):
        meta_p = layer_dir.with_suffix("")  # not used; files include full names
        # Expect files: <name>.signs.npy, <name>.alpha_fp16.npy, <name>.meta.json
        # We don't know the name here; layer_dir is expected to be the directory and basename prefix is provided by caller.
        raise NotImplementedError("Provide explicit file paths via load_from_files")

    def load_from_files(self, signs_path: Path, alpha_path: Path, meta_path: Path):
        # Read meta
        with open(meta_path, "r") as f:
            meta = json.load(f)
        n = int(meta["n"]) if "n" in meta else int(meta.get("framing", {}).get("n", 8))
        framing = meta.get("framing", {})
        crc_meta = int(framing.get("crc16", 0))
        # Load payloads
        cells_signs = np.load(signs_path)
        cells_alpha = np.load(alpha_path)
        # CRC verify
        crc = crc16_ccitt(cells_signs.tobytes())
        crc = crc16_ccitt(cells_alpha.tobytes(), init=crc)
        if crc_meta and (crc != crc_meta):
            raise ValueError(f"CRC mismatch: meta={crc_meta} computed={crc}")
        # Unpack
        order = BitOrder(pi=tuple(range(n)))
        S = unpack_signs(cells_signs, order)  # (K, N) in numpy int8 {-1, +1}
        alpha = unpack_alpha_fp16(cells_alpha, order)  # (N,) float32
        if S.shape[1] != self.out_features or S.shape[0] != self.in_features:
            # Some exports may use (K,N)=(in,out). Ensure match; if not, try transpose fallback
            if S.shape == (self.out_features, self.in_features):
                S = S.T
            else:
                raise ValueError(f"Shape mismatch: got {S.shape}, expected (in,out)=({self.in_features},{self.out_features})")
        # Build float weight
        W = (S.astype(np.float32) * alpha.reshape(1, -1)).astype(np.float32)  # (in,out)
        self.weight.copy_(torch.from_numpy(W))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        y = x @ self.weight
        if self.use_bias and self.bias is not None:
            y = y + self.bias
        return y
