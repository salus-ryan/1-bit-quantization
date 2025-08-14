from __future__ import annotations

import numpy as np
from typing import Iterable, List, Tuple, Optional

Array = np.ndarray


class BitOrder:
    """Duck-typed minimal interface to match the skeleton's BitOrder.
    Only requires n, decode_code(c:int)->Array and encode_cell(b:Array)->int if used.
    Here we only need n and decode_code to build cells from bit chunks.
    """
    n: int
    def decode_code(self, c: int) -> Array:  # pragma: no cover - provided by caller
        raise NotImplementedError


def _pack_bits_to_cells(bits: List[int], order: BitOrder) -> Tuple[Array, int]:
    n = int(order.n)
    L = (len(bits) + n - 1) // n
    cells = np.zeros((n, L), dtype=np.uint8)
    for i in range(L):
        chunk = bits[i * n : (i + 1) * n]
        if len(chunk) < n:
            chunk = chunk + [0] * (n - len(chunk))
        code = 0
        for j, bit in enumerate(chunk):
            code |= (int(bit) & 1) << j
        cells[:, i] = order.decode_code(code)
    return cells, L


def _ints_to_bits_le(vals: Array, width: int) -> List[int]:
    vals = np.asarray(vals).reshape(-1)
    out: List[int] = []
    mask = (1 << width) - 1
    for v in vals:
        iv = int(v) & mask
        for j in range(width):
            out.append((iv >> j) & 1)
    return out


def _bits_to_ints_le(bits: List[int], width: int, count: int) -> Array:
    out = np.zeros(count, dtype=np.int64)
    for i in range(count):
        v = 0
        for j in range(width):
            v |= (int(bits[i * width + j]) & 1) << j
        out[i] = v
    return out


# ------------------------ Sign bitplane packing -------------------------------

def signs_to_bits(signs: Array, ternary_zero: bool = True) -> List[int]:
    """Map signs in {+1,-1,0} to bits. If ternary_zero True, 0 -> 0.
    Returns flat list of bits LSB-first per stream ordering (row-major)."""
    S = np.asarray(signs)
    bits = (S > 0).astype(np.uint8).reshape(-1)
    return [int(b) for b in bits]


def pack_signs(signs: Array, order: BitOrder) -> Tuple[Array, int]:
    """Pack sign bitplane into n-dot Braille cells. Returns (cells, L)."""
    bits = signs_to_bits(signs)
    return _pack_bits_to_cells(bits, order)


def unpack_signs(cells: Array, order: BitOrder, length: int) -> Array:
    """Unpack sign bits from cells to {+1,-1} vector of given length.
    Note: caller must provide length in elements, not bits, to truncate padding."""
    # Rebuild bits by enumerating codes
    n, L = cells.shape
    bits: List[int] = []
    for i in range(L):
        # invert as in skeleton: decode_code already gave physical bits; we only have cells
        # We need to reconstruct codes: find code whose decode gives column cells[:,i]
        # For speed, compute integer code directly since cells[:,i] are physical positions.
        # We do not know the physical mapping here; rely on encode_cell if available.
        # Fallback: brute-force code from bits reading along logical j using the inverse mapping
        col = cells[:, i].astype(np.uint8)
        # Use order.encode_cell if present
        if hasattr(order, 'encode_cell'):
            code = int(order.encode_cell(col))
        else:
            # assume identity mapping
            code = 0
            for j in range(n):
                code |= (int(col[j]) & 1) << j
        for j in range(n):
            bits.append((code >> j) & 1)
    bits = bits[:length]
    S = np.array(bits, dtype=np.int8)
    S = np.where(S > 0, 1, -1).astype(np.int8)
    return S


# ------------------------ Scale packing (fp16) --------------------------------

def pack_alpha_fp16(alpha: Array, order: BitOrder) -> Tuple[Array, int]:
    """Pack per-group scales alpha as IEEE fp16 bit patterns into cells."""
    a = np.asarray(alpha, dtype=np.float16).reshape(-1)
    u16 = a.view(np.uint16)
    bits = _ints_to_bits_le(u16, 16)
    return _pack_bits_to_cells(bits, order)


def unpack_alpha_fp16(cells: Array, order: BitOrder, count: int) -> Array:
    n, L = cells.shape
    bits: List[int] = []
    for i in range(L):
        col = cells[:, i].astype(np.uint8)
        if hasattr(order, 'encode_cell'):
            code = int(order.encode_cell(col))
        else:
            code = 0
            for j in range(n):
                code |= (int(col[j]) & 1) << j
        for j in range(n):
            bits.append((code >> j) & 1)
    total_bits = 16 * count
    bits = bits[:total_bits]
    u16 = _bits_to_ints_le(bits, 16, count).astype(np.uint16)
    a = u16.view(np.float16)
    return a.astype(np.float32)
