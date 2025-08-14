from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from braille_quant.io.capsules import CapsuleStore, make_cfg


def main():
    ap = argparse.ArgumentParser(description="Index vectors as Concept Capsules (MU16)")
    ap.add_argument("vecs", type=Path, help=".npy file: shape (N,d) or (d,)")
    ap.add_argument("store", type=Path, help="Capsule store root directory")
    ap.add_argument("space_id", type=str)
    ap.add_argument("model_id", type=str)
    ap.add_argument("pi_id", type=str)
    ap.add_argument("--delta_q16", type=int, default=1024)
    ap.add_argument("--concept_ids", type=Path, default=None, help="Optional .txt with N lines concept_id; else use row index")
    ap.add_argument("--version", type=int, default=1)
    args = ap.parse_args()

    X = np.load(args.vecs)
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    N, d = X.shape

    cids = None
    if args.concept_ids is not None and args.concept_ids.exists():
        cids = [line.strip() for line in args.concept_ids.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(cids) != N:
            raise ValueError("concept_ids length must match number of vectors")

    cfg = make_cfg(args.space_id, args.model_id, args.pi_id, dim=d, delta_q16=args.delta_q16)
    store = CapsuleStore(args.store)

    added = 0
    for i in range(N):
        cid = cids[i] if cids is not None else f"row:{i}"
        cap_id = store.add_mu(X[i], cfg, concept_id=cid, version=args.version)
        added += 1
    print(json.dumps({"added": added, "dim": d, "store": str(args.store)}, sort_keys=True))


if __name__ == "__main__":
    main()
