from __future__ import annotations

from typing import Any, Dict

try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None

# Optional third-party adapters. These imports are best-effort and may fail if
# the packages are not installed. In that case, this module will raise and the
# caller should fall back to the local approximation.
bitnet_convert = None
onebit_convert = None
qest_convert = None

# Hypothetical import patterns (adjust if you vendor real adapters):
try:  # BitNet adapter
    from bitnet import convert_model as bitnet_convert  # type: ignore
except Exception:
    bitnet_convert = None

try:  # OneBit adapter
    from onebit import convert_model as onebit_convert  # type: ignore
except Exception:
    onebit_convert = None

try:  # QeST adapter
    from qest import convert_model as qest_convert  # type: ignore
except Exception:
    qest_convert = None


def _require_torch():
    if torch is None:
        raise RuntimeError("torch not available for quant adapters")


def _apply_bitnet(model: Any) -> Dict[str, Any]:
    if bitnet_convert is None:
        raise RuntimeError("BitNet adapter not available (install or vendor required)")
    bitnet_convert(model)
    return {"quant": "bitnet", "used_adapter": "bitnet.convert_model"}


def _apply_onebit(model: Any) -> Dict[str, Any]:
    if onebit_convert is None:
        raise RuntimeError("OneBit adapter not available (install or vendor required)")
    onebit_convert(model)
    return {"quant": "onebit", "used_adapter": "onebit.convert_model"}


def _apply_qest(model: Any) -> Dict[str, Any]:
    if qest_convert is None:
        raise RuntimeError("QeST adapter not available (install or vendor required)")
    qest_convert(model)
    return {"quant": "qest", "used_adapter": "qest.convert_model"}


def _apply_ours(model: Any) -> Dict[str, Any]:
    # Prefer external adapter if you later vendor one; otherwise indicate to caller to fallback.
    raise RuntimeError("Use local fallback for 'ours' 1-bit (no external adapter)")


def apply_quantization(model: Any, quant: str) -> Dict[str, Any]:
    """Attempt to apply external/adapted quantizers for full fidelity.

    This function intentionally raises if the requested adapter is unavailable,
    so the caller can fall back to the local approximation.
    """
    _require_torch()
    q = (quant or "none").lower()
    if q in ("none", "fp32", "fp16", "bf16"):
        return {"quant": q, "used_adapter": None}
    if q in ("ours", "1bit", "1bit_ours"):
        return _apply_ours(model)
    if q == "bitnet":
        return _apply_bitnet(model)
    if q == "onebit":
        return _apply_onebit(model)
    if q == "qest":
        return _apply_qest(model)
    raise RuntimeError(f"Unknown quant mode: {quant}")
