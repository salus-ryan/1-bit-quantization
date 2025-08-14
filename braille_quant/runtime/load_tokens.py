from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

from n_dot_braille_moment_encoding_python_reference_skeleton import BitOrder
from braille_quant.pack.weights import unpack_signs, unpack_alpha_fp16
from braille_quant.utils.crc import crc16_ccitt


def _reconstruct_weight(signs_path: Path, alpha_path: Path, meta_path: Path) -> np.ndarray:
    with open(meta_path, "r") as f:
        meta = json.load(f)
    framing = meta.get("framing", {})
    n = int(framing.get("n", meta.get("n", 8)))
    crc_meta = int(framing.get("crc16", 0))
    shape = meta.get("shape", None)
    if shape is None or len(shape) != 2:
        raise ValueError("Missing or invalid 'shape' in meta; expected [K, N]")
    K, N = int(shape[0]), int(shape[1])

    cells_signs = np.load(signs_path)
    cells_alpha = np.load(alpha_path)
    crc = crc16_ccitt(cells_signs.tobytes())
    crc = crc16_ccitt(cells_alpha.tobytes(), init=crc)
    if crc_meta and (crc != crc_meta):
        raise ValueError(f"CRC mismatch: meta={crc_meta} computed={crc}")

    order = BitOrder(pi=tuple(range(n)))
    # Unpack with correct lengths
    S = unpack_signs(cells_signs, order, length=K * N).reshape(K, N)  # (K,N) int8 {-1, +1}
    alpha = unpack_alpha_fp16(cells_alpha, order, count=N)  # (N,) float32
    W = (S.astype(np.float32) * alpha.reshape(1, -1)).astype(np.float32)  # (K,N)
    # Return as (out,in) for PyTorch Linear weight layout
    return W.T  # (N,K) -> (out, in)


def apply_braille_tokens_to_model(model: "nn.Module", tokens_dir: str | Path) -> Dict[str, str]:
    """Load Braille tokens from tokens_dir/manifest.json and assign to matching nn.Linear.

    Returns a dict mapping layer name -> status ("applied"/"skipped").
    """
    if torch is None or nn is None:
        raise ImportError("PyTorch is required")
    tokens_dir = Path(tokens_dir)
    with open(tokens_dir / "manifest.json", "r") as f:
        manifest = json.load(f)
    # Build a mapping that tolerates '.weight' suffix differences between params and modules
    by_name = {}
    for entry in manifest.get("layers", []):
        nm = entry["name"]
        by_name[nm] = entry
        if nm.endswith(".weight"):
            by_name[nm[:-7]] = entry  # also map without '.weight'

    status: Dict[str, str] = {}
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if name not in by_name:
            status[name] = "skipped"
            continue
        files = by_name[name]["files"]
        signs_path = tokens_dir / files["signs"]
        alpha_path = tokens_dir / files["alpha"]
        meta_path = tokens_dir / files["meta"]
        W = _reconstruct_weight(signs_path, alpha_path, meta_path)  # (out,in)
        Wo, Wi = W.shape
        if Wo != module.out_features or Wi != module.in_features:
            status[name] = f"skipped_shape_mismatch({W.shape} vs ({module.out_features},{module.in_features}))"
            continue
        with torch.no_grad():
            module.weight.data.copy_(torch.from_numpy(W))
        status[name] = "applied"
    return status
