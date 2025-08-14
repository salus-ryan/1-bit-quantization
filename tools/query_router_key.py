from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from braille_quant.io.bit import split_header_payload, unpack_mu16


def shard_key(blob: bytes, shards: int | None = None) -> dict:
    header, payload = split_header_payload(blob)
    h = hashlib.blake2b(header + payload, digest_size=32).hexdigest()
    out = {"hash": h}
    if shards and shards > 0:
        # use first 8 bytes for stable modulo
        v = int(h[:16], 16)
        out["shard"] = int(v % shards)
        out["shards"] = int(shards)
    return out


message = "Compute a deterministic routing key from a BIT blob; optional shard index."

def main():
    ap = argparse.ArgumentParser(description=message)
    ap.add_argument("bit_path", type=Path, help="Path to .bit blob (MU16)")
    ap.add_argument("--shards", type=int, default=None, help="If provided, compute shard = hash % shards")
    args = ap.parse_args()

    blob = args.bit_path.read_bytes()
    info = shard_key(blob, shards=args.shards)
    up = unpack_mu16(blob)
    info.update({
        "ctx_hash64": f"{up.ctx_hash64:016x}",
        "dim": int(up.cfg.dim),
        "kind": int(up.cfg.kind),
        "delta_q16": int(up.cfg.delta_q16),
    })
    print(json.dumps(info, sort_keys=True))


if __name__ == "__main__":
    main()
