from __future__ import annotations

from typing import Iterable, Iterator, Tuple

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = None


def iter_linear_weights(model: "nn.Module", include_bias: bool = False) -> Iterator[Tuple[str, "torch.Tensor"]]:
    """Yield (name, weight_tensor) for nn.Linear modules in a HF model.
    Biases are yielded if include_bias is True.
    """
    if nn is None:
        raise ImportError("PyTorch is required for HF model iteration")
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            yield f"{name}.weight", module.weight.data
            if include_bias and module.bias is not None:
                yield f"{name}.bias", module.bias.data
