from __future__ import annotations

from pathlib import Path
from typing import Iterator, Tuple

import numpy as np

try:  # pragma: no cover
    import gguf  # from llama.cpp python tools
    _GGUF_OK = True
except Exception:  # pragma: no cover
    gguf = None
    _GGUF_OK = False


def available() -> bool:
    return _GGUF_OK


def iter_weight_matrices(gguf_path: str | Path) -> Iterator[Tuple[str, np.ndarray]]:
    """Yield (name, weight_array) for 2D tensors from a GGUF file.

    Shapes come out as numpy arrays. We return them in (out, in) layout if possible.
    """
    if not _GGUF_OK:
        raise ImportError("Package 'gguf' is required to read GGUF files.")
    reader = gguf.GGUFReader(gguf_path)
    # tensors is a list of (name, tensor)
    for t in reader.tensors:
        name = t.name
        arr = t.data  # numpy array
        if arr is None:
            continue
        if arr.ndim != 2:
            continue
        # Heuristic: many models store (rows, cols) = (out, in)
        Y, X = arr.shape
        # Yield as (out, in)
        yield name, arr.astype(np.float32, copy=False)
