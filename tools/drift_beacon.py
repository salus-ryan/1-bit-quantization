from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from braille_quant.io.bit import (
    ConfigV1,
    Kind,
    pack_mu16,
    unpack_mu16,
    encode_calib_stats_v1,
    encode_results_v1,
    ctx_hash64,
)


def pop_mean_cov(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    N, d = X.shape
    if N == 0:
        return np.zeros(d, dtype=np.float32), np.zeros((d, d), dtype=np.float32)
    mu = X.mean(axis=0)
    xc = X - mu
    Sigma = (xc.T @ xc) / float(N)
    return mu.astype(np.float32), Sigma.astype(np.float32)


def load_ref_mu(ref_bit: Optional[Path], ref_mu: Optional[Path]) -> Optional[np.ndarray]:
    if ref_mu is not None:
        return np.asarray(np.load(ref_mu), dtype=np.float32).reshape(-1)
    if ref_bit is not None:
        up = unpack_mu16(ref_bit.read_bytes())
        return up.mu.astype(np.float32)
    return None


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main():
    ap = argparse.ArgumentParser(description="Emit a Drift Beacon BIT with CALIB_STATS_V1 + RESULTS_V1 TLVs")
    ap.add_argument("vecs", type=Path, help=".npy matrix of shape (N,d) from a time window")
    ap.add_argument("out_bit", type=Path, help="Output .bit beacon path")
    ap.add_argument("space_id", type=str)
    ap.add_argument("model_id", type=str)
    ap.add_argument("pi_id", type=str)
    ap.add_argument("--delta_q16", type=int, default=1024)
    ap.add_argument("--kind", type=str, default="embeds", choices=["embeds", "logits"])
    ap.add_argument("--ref_bit", type=Path, default=None, help="Optional reference MU16 passport .bit")
    ap.add_argument("--ref_mu", type=Path, default=None, help="Optional reference μ .npy; overrides --ref_bit if set")
    ap.add_argument("--tau_mu", type=float, default=None, help="Threshold for ||Δμ|| trigger")
    ap.add_argument("--tau_trS", type=float, default=None, help="Threshold for tr(ΔΣ) trigger")
    ap.add_argument("--sds_w_mu", type=float, default=1.0, help="Weight for normalized mean drift in SDS")
    ap.add_argument("--sds_w_trS", type=float, default=0.0, help="Weight for normalized trace drift in SDS")
    ap.add_argument("--hmac_key_hex", type=str, default=None, help="Optional HMAC key in hex; if set, adds HMAC_V1 TLV")
    ap.add_argument("--t0", type=int, default=None)
    ap.add_argument("--t1", type=int, default=None)
    args = ap.parse_args()

    X = np.load(args.vecs)
    if X.ndim != 2:
        raise ValueError("vecs must be a 2D array (N,d)")
    N, d = X.shape

    mu, Sigma = pop_mean_cov(X)
    ref_mu = load_ref_mu(args.ref_bit, args.ref_mu)

    # Compute results
    res = {
        "W": int(N),
        "kind": args.kind,
    }
    if ref_mu is not None:
        if ref_mu.shape[0] != d:
            raise ValueError("ref mu dim mismatch")
        dmu = mu - ref_mu
        res["norm_dmu"] = float(np.linalg.norm(dmu))
        res["cos_mu"] = cosine(mu, ref_mu)
    else:
        res["norm_dmu"] = None
        res["cos_mu"] = None

    res["tr_Sigma"] = float(np.trace(Sigma))

    # SDS: combine normalized mean drift and normalized trace drift
    eps = 1e-8
    mu_norm = None
    trS_norm = None
    if ref_mu is not None:
        # normalize mean drift by RMS std from current Sigma
        std = np.sqrt(np.maximum(np.diag(Sigma).astype(np.float64), eps))
        rms_std = float(np.sqrt(np.mean(std**2)))
        if rms_std > 0:
            mu_norm = float(res["norm_dmu"] / rms_std)
    # normalize trace by average variance scale (per-dim)
    trS = float(np.trace(Sigma))
    trS_norm = float(trS / (float(d) + eps))  # average variance
    # Combine
    sds = None
    if (mu_norm is not None) or (trS_norm is not None):
        w_mu = float(args.sds_w_mu)
        w_tr = float(args.sds_w_trS)
        # simple weighted root-sum-square
        m = (w_mu * (mu_norm or 0.0)) ** 2 + (w_tr * (trS_norm or 0.0)) ** 2
        sds = float(np.sqrt(m))
    res["mu_norm"] = mu_norm
    res["trS_norm"] = trS_norm
    res["SDS"] = sds

    # Threshold triggers
    trig = {}
    if args.tau_mu is not None and res.get("norm_dmu") is not None:
        trig["mu"] = bool(res["norm_dmu"] > float(args.tau_mu))
    if args.tau_trS is not None:
        trig["trS"] = bool(res["tr_Sigma"] > float(args.tau_trS))
    if trig:
        res["triggers"] = trig

    t1 = int(args.t1 if args.t1 is not None else time.time())
    t0 = int(args.t0 if args.t0 is not None else (t1 - 300))  # default 5-minute window

    # Build MU16 passport using current mu; include stats/results TLVs
    cfg = ConfigV1(
        space_id=args.space_id,
        model_id=args.model_id,
        pi_id=args.pi_id,
        dim=d,
        kind=int(Kind.MU16),
        delta_q16=int(args.delta_q16),
    )

    stats_tlv = (int(11), encode_calib_stats_v1(mu, Sigma, float(N), t0, t1))  # CALIB_STATS_V1
    results_tlv = (int(10), encode_results_v1(res))  # RESULTS_V1
    hkey = bytes.fromhex(args.hmac_key_hex) if args.hmac_key_hex else None
    pr = pack_mu16(mu, cfg, flags={"beacon": 1}, include_manifest=True, extra_tlvs=(stats_tlv, results_tlv), hmac_key=hkey)

    args.out_bit.parent.mkdir(parents=True, exist_ok=True)
    args.out_bit.write_bytes(pr.blob)

    print(json.dumps({
        "wrote": str(args.out_bit),
        "ctx_hash64": f"{ctx_hash64(cfg.space_id, cfg.model_id, cfg.pi_id, cfg.dim):016x}",
        "dim": d,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
