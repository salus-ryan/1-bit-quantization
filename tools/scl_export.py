from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from braille_quant.io.bit import split_header_payload, tlv_iter, TLV, decode_calib_stats_v1, unpack_mu16


def main():
    ap = argparse.ArgumentParser(description="Export BIT beacon CALIB_STATS_V1 to SCL Gaussian .npz")
    ap.add_argument("bit_path", type=Path, help="Input .bit (must contain CALIB_STATS_V1)")
    ap.add_argument("out_npz", type=Path, help="Output .npz with mu,Sigma,W,t0,t1")
    args = ap.parse_args()

    blob = args.bit_path.read_bytes()
    header, _ = split_header_payload(blob)

    off = 12
    stats = None
    for t, v in tlv_iter(header, offset=off):
        if t == TLV.CALIB_STATS_V1:
            stats = decode_calib_stats_v1(v)
        if t == TLV.END:
            break
    if stats is None:
        # Fallback: derive mu from payload, Sigma zeros
        up = unpack_mu16(blob)
        mu = up.mu.astype(np.float32)
        Sigma = np.zeros((mu.size, mu.size), dtype=np.float32)
        W, t0, t1 = float(0.0), 0, 0
    else:
        mu = stats["mu"].astype(np.float32)
        Sigma = stats["Sigma"].astype(np.float32)
        W = float(stats.get("W", 0.0))
        t0 = int(stats.get("t0", 0)); t1 = int(stats.get("t1", 0))
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_npz, mu=mu, Sigma=Sigma, W=np.float32(W), t0=np.int64(t0), t1=np.int64(t1))
    meta = {"dim": int(mu.size)}
    print(json.dumps({"wrote": str(args.out_npz), "meta": meta}, sort_keys=True))


if __name__ == "__main__":
    main()
