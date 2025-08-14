from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from braille_quant.io.bit import ConfigV1, Kind, pack_mu16, ctx_hash64


def main():
    ap = argparse.ArgumentParser(description="Emit a Centroid Passport BIT (MU16)")
    ap.add_argument("mu_path", type=Path, help="Path to numpy .npy file containing float32/float64 vector μ of shape (d,)")
    ap.add_argument("out_path", type=Path, help="Output path for .bit blob")
    ap.add_argument("space_id", type=str, help="Logical embedding space identifier")
    ap.add_argument("model_id", type=str, help="Model identifier (e.g., TinyLlama-1.1B-Chat)")
    ap.add_argument("pi_id", type=str, help="Permutation / process identifier for meaning pipeline")
    ap.add_argument("--delta_q16", type=int, default=1024, help="Quant step in Q0.16 units (step = delta_q16/65536). Default≈0.015625")
    ap.add_argument(
        "--flags",
        type=str,
        default=None,
        help='JSON string of flags to embed (e.g., "{\"has_cov\":1}")',
    )
    ap.add_argument("--manifest", action="store_true", help="Include CAP_MANIFEST_V1 TLV with size/delta/created_at")
    args = ap.parse_args()

    mu = np.load(args.mu_path)
    mu = np.asarray(mu, dtype=np.float32).reshape(-1)
    d = mu.size

    cfg = ConfigV1(
        space_id=args.space_id,
        model_id=args.model_id,
        pi_id=args.pi_id,
        dim=d,
        kind=int(Kind.MU16),
        delta_q16=int(args.delta_q16),
    )

    flags = json.loads(args.flags) if args.flags else None

    pr = pack_mu16(mu, cfg, flags=flags, include_manifest=args.manifest)

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_bytes(pr.blob)

    print("wrote:", str(args.out_path))
    print("ctx_hash64:", ctx_hash64(cfg.space_id, cfg.model_id, cfg.pi_id, cfg.dim))
    print("dim:", d, "step:", cfg.step())


if __name__ == "__main__":
    main()
