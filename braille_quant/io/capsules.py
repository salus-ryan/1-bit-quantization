from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .bit import ConfigV1, Kind, pack_mu16, unpack_mu16, ctx_hash64


@dataclass(frozen=True)
class CapsuleId:
    ctx_hash64: int
    payload_hash_b2_256: str  # hex

    def as_key(self) -> str:
        return f"{self.ctx_hash64:016x}:{self.payload_hash_b2_256}"


class CapsuleStore:
    """Filesystem-backed capsule store.

    Layout:
      root/
        index.jsonl           # lines of {key, path, concept_id, version, dim, kind}
        blobs/<ctx>/<hash>.bit
    Dedup key: (ctx_hash64, BLAKE2b-256(payload)).
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "blobs").mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.jsonl"
        self._inmem: Dict[str, Dict] = {}
        if self.index_path.exists():
            with self.index_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    self._inmem[rec["key"]] = rec

    # ----------------------- helpers -----------------------
    @staticmethod
    def _payload_hash(payload: bytes) -> str:
        return hashlib.blake2b(payload, digest_size=32).hexdigest()

    @staticmethod
    def _split_blob(blob: bytes) -> Tuple[int, bytes, ConfigV1]:
        up = unpack_mu16(blob)
        # payload is int16 stream at the tail; recompute by re-serializing q is unnecessary.
        # We must reconstruct payload bytes from mu? No: we can't recover q uniquely from mu.
        # Instead, derive payload by slicing based on cfg.dim and end-2 CRC.
        # Find TLV_END and payload start by re-parsing: unpack_mu16 already validated length.
        d = int(up.cfg.dim)
        payload = blob[-2 - d * 2 : -2]
        return up.ctx_hash64, payload, up.cfg

    def _blob_path(self, ctx: int, payload_hash: str) -> Path:
        return self.root / "blobs" / f"{ctx:016x}" / f"{payload_hash}.bit"

    def _ensure_parent(self, p: Path):
        p.parent.mkdir(parents=True, exist_ok=True)

    # ----------------------- public API -----------------------
    def add_mu(self, mu: np.ndarray, cfg: ConfigV1, concept_id: str, version: int,
               flags: Optional[Dict[str, int]] = None, include_manifest: bool = True) -> CapsuleId:
        pr = pack_mu16(mu, cfg, flags=flags, include_manifest=include_manifest)
        return self.add_blob(pr.blob, concept_id=concept_id, version=version)

    def add_blob(self, blob: bytes, concept_id: str, version: int) -> CapsuleId:
        ctx, payload, cfg = self._split_blob(blob)
        ph = self._payload_hash(payload)
        cap_id = CapsuleId(ctx_hash64=ctx, payload_hash_b2_256=ph)
        key = cap_id.as_key()
        if key in self._inmem:
            return cap_id
        # Persist blob
        p = self._blob_path(ctx, ph)
        self._ensure_parent(p)
        p.write_bytes(blob)
        # Index record
        rec = {
            "key": key,
            "path": str(p.relative_to(self.root)),
            "concept_id": concept_id,
            "version": int(version),
            "dim": int(cfg.dim),
            "kind": int(cfg.kind),
        }
        with self.index_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
        self._inmem[key] = rec
        return cap_id

    def exists(self, cap_id: CapsuleId) -> bool:
        return cap_id.as_key() in self._inmem

    def path_for(self, cap_id: CapsuleId) -> Path:
        rec = self._inmem.get(cap_id.as_key())
        if not rec:
            raise KeyError("capsule not found in index")
        return self.root / rec["path"]

    def load_blob(self, cap_id: CapsuleId) -> bytes:
        return self.path_for(cap_id).read_bytes()

    def list(self) -> List[Dict]:
        return list(self._inmem.values())

    def batch_dequant(self, cap_ids: Iterable[CapsuleId]) -> np.ndarray:
        mu_list: List[np.ndarray] = []
        d_ref: Optional[int] = None
        for cid in cap_ids:
            blob = self.load_blob(cid)
            up = unpack_mu16(blob)
            if d_ref is None:
                d_ref = int(up.cfg.dim)
            elif d_ref != int(up.cfg.dim):
                raise ValueError("dimension mismatch in batch_dequant")
            mu_list.append(up.mu.astype(np.float32, copy=False))
        if d_ref is None:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack(mu_list, axis=0)


# Convenience helper to build cfg for a space

def make_cfg(space_id: str, model_id: str, pi_id: str, dim: int, delta_q16: int = 1024) -> ConfigV1:
    return ConfigV1(
        space_id=space_id,
        model_id=model_id,
        pi_id=pi_id,
        dim=int(dim),
        kind=int(Kind.MU16),
        delta_q16=int(delta_q16),
    )
