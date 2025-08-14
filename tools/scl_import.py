from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from braille_quant.io.bit import (
    ConfigV1,
    Kind,
    pack_mu16,
    encode_calib_stats_v1,
    encode_results_v1,
)


ess = """
Import an SCL Gaussian .npz (mu, Sigma, optional W,t0,t1) and emit a BIT beacon (.bit)
containing CALIB_STATS_V1 and RESULTS_V1 TLVs. Optionally sign with HMAC.
"""

def main():
    ap = argparse.ArgumentParser(description=ess)
    ap.add_argument("npz_path", type=Path, help="Input .npz with mu,Sigma,(W,t0,t1)")
    ap.add_argument("out_bit", type=Path, help="Output .bit path")
    ap.add_argument("space_id", type=str)
    ap.add_argument("model_id", type=str)
    ap.add_argument("pi_id", type=str)
    ap.add_argument("--delta_q16", type=int, default=1024)
    ap.add_argument("--hmac_key_hex", type=str, default=None)
    args = ap.parse_args()

    data = np.load(args.npz_path)
    mu = np.asarray(data["mu"], dtype=np.float32).reshape(-1)
    Sigma = np.asarray(data["Sigma"], dtype=np.float32)
    d = mu.size
    if Sigma.shape != (d, d):
        raise SystemExit(f"Sigma shape {Sigma.shape} != ({d},{d})")
    W = float(data["W"]) if "W" in data else 0.0
    t0 = int(data["t0"]) if "t0" in data else 0
    t1 = int(data["t1"]) if "t1" in data else 0

    cfg = ConfigV1(space_id=args.space_id, model_id=args.model_id, pi_id=args.pi_id,
                   dim=d, kind=int(Kind.MU16), delta_q16=int(args.delta_q16))
    stats_tlv = (int(11), encode_calib_stats_v1(mu, Sigma, float(W), int(t0), int(t1)))
    # Minimal results with trace and W for convenience
    results = {"W": int(W), "tr_Sigma": float(np.trace(Sigma))}
    res_tlv = (int(10), encode_results_v1(results))

    hkey = bytes.fromhex(args.hmac_key_hex) if args.hmac_key_hex else None
    pr = pack_mu16(mu, cfg, flags={"scl_import": 1}, include_manifest=True,
                   extra_tlvs=(stats_tlv, res_tlv), hmac_key=hkey)

    args.out_bit.parent.mkdir(parents=True, exist_ok=True)
    args.out_bit.write_bytes(pr.blob)
    print(json.dumps({"wrote": str(args.out_bit), "dim": d}, sort_keys=True))


if __name__ == "__main__":
    main()
