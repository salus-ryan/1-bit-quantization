from __future__ import annotations

from typing import Iterable

# CRC-16-CCITT (X25) polynomial 0x1021, init 0xFFFF, reflect out disabled, xorout 0xFFFF
# Common for lightweight container integrity checks.

def crc16_ccitt(data: bytes, init: int = 0xFFFF) -> int:
    crc = init & 0xFFFF
    for b in data:
        crc ^= (b << 8) & 0xFFFF
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc ^ 0xFFFF


def crc16_cat(*chunks: Iterable[bytes], init: int = 0xFFFF) -> int:
    crc = init & 0xFFFF
    for chunk in chunks:
        crc = _crc16_update(crc, chunk)
    return crc ^ 0xFFFF


def _crc16_update(crc: int, data: bytes) -> int:
    c = crc & 0xFFFF
    for b in data:
        c ^= (b << 8) & 0xFFFF
        for _ in range(8):
            if c & 0x8000:
                c = ((c << 1) ^ 0x1021) & 0xFFFF
            else:
                c = (c << 1) & 0xFFFF
    return c
