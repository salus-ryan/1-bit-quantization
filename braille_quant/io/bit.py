from __future__ import annotations

import enum
import json
import struct
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from ..utils.crc import crc16_ccitt

# --------------------------------------------------------------------------------------
# Simple TLV wire format (network byte order / big endian for multi-byte ints)
#  - T: 1 byte (uint8)
#  - L: 2 bytes (uint16, big-endian)
#  - V: L bytes
# Header layout (Version 1):
#  [magic(4) = b'BIT\x01'] [ctx_hash64(8)] [TLV... until TLV_END] [payload ...] [CRC16(2)]
#  - CRC16 covers header (without magic) + payload; specifically bytes after magic through end-2.
# --------------------------------------------------------------------------------------

MAGIC = b"BIT\x01"
VERSION = 1


class TLV(enum.IntEnum):
    END = 0
    CONFIG_V1 = 1
    FLAGS_V1 = 2
    CAP_MANIFEST_V1 = 3
    RESULTS_V1 = 10
    CALIB_STATS_V1 = 11
    POLICY_TLV_V1 = 12
    HMAC_V1 = 250  # optional, if present appears before END and CRC


class Kind(enum.IntEnum):
    MU16 = 1
    MU16_DIFF = 2
    ANCHOR_V1 = 3


@dataclass(frozen=True)
class ConfigV1:
    space_id: str
    model_id: str
    pi_id: str  # permutation / bit-order or process id for meaning
    dim: int
    kind: int  # from Kind
    delta_q16: int  # quant step in Q0.16 (step = delta_q16 / 65536)

    def step(self) -> float:
        return float(self.delta_q16) / 65536.0

    def to_json_bytes(self) -> bytes:
        # Canonicalize JSON: sorted keys, no whitespace
        obj = {
            "space_id": self.space_id,
            "model_id": self.model_id,
            "pi_id": self.pi_id,
            "dim": int(self.dim),
            "kind": int(self.kind),
            "delta_q16": int(self.delta_q16),
        }
        return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


# --------------------------------------------------------------------------------------
# Hashing helpers
# --------------------------------------------------------------------------------------

def blake2b_64(data: bytes) -> int:
    import hashlib
    h = hashlib.blake2b(data, digest_size=8)
    return int.from_bytes(h.digest(), byteorder="big", signed=False)


def ctx_hash64(space_id: str, model_id: str, pi_id: str, dim: int) -> int:
    # Stable context hash over canonical JSON of key fields
    payload = json.dumps(
        {"space_id": space_id, "model_id": model_id, "pi_id": pi_id, "dim": int(dim)},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return blake2b_64(payload)


# --------------------------------------------------------------------------------------
# TLV encode/decode
# --------------------------------------------------------------------------------------

def _tlv_pack(t: int, v: bytes) -> bytes:
    if t == TLV.END:
        return struct.pack(">BH", TLV.END, 0)
    return struct.pack(">BH", int(t) & 0xFF, len(v) & 0xFFFF) + v


def tlv_iter(buf: bytes, offset: int = 0):
    i = offset
    n = len(buf)
    while i + 3 <= n:
        t, L = struct.unpack_from(">BH", buf, i)
        i += 3
        if t == TLV.END:
            yield (t, b"")
            return
        if i + L > n:
            raise ValueError("TLV length exceeds buffer")
        v = buf[i : i + L]
        i += L
        yield (t, v)
    # If we reached here without END, caller decides whether that's an error


# --------------------------------------------------------------------------------------
# MU16 pack/unpack
# --------------------------------------------------------------------------------------

def _quant_mu_to_int16(mu: np.ndarray, step: float) -> np.ndarray:
    q = np.rint(np.asarray(mu, dtype=np.float64) / float(step)).astype(np.int64)
    q = np.clip(q, -32768, 32767).astype(np.int16)
    return q


def _dequant_int16_to_mu(q: np.ndarray, step: float) -> np.ndarray:
    return q.astype(np.float32) * float(step)


@dataclass
class PackResult:
    blob: bytes
    header_len: int  # up to (but excluding) payload; useful for zero-copy mmap semantics
    payload_len: int


def pack_mu16(mu_fp32: np.ndarray, cfg: ConfigV1, flags: Optional[Dict[str, int]] = None,
              include_manifest: bool = False, extra_tlvs: Optional[Tuple[Tuple[int, bytes], ...]] = None,
              hmac_key: Optional[bytes] = None) -> PackResult:
    d = int(cfg.dim)
    mu = np.asarray(mu_fp32, dtype=np.float32).reshape(-1)
    if mu.size != d:
        raise ValueError(f"mu size {mu.size} != cfg.dim {d}")

    step = cfg.step()
    q = _quant_mu_to_int16(mu, step)
    payload = q.tobytes(order="C")  # little-endian platform order for int16

    # TLVs
    tlvs = []
    tlvs.append(_tlv_pack(TLV.CONFIG_V1, cfg.to_json_bytes()))

    if flags:
        # simple flags dict -> canonical JSON
        v = json.dumps(flags, sort_keys=True, separators=(",", ":")).encode("utf-8")
        tlvs.append(_tlv_pack(TLV.FLAGS_V1, v))

    if include_manifest:
        manifest = {
            "d": d,
            "delta_q16": int(cfg.delta_q16),
            "size_bytes": len(payload),
            "created_at": int(time.time()),
        }
        tlvs.append(_tlv_pack(TLV.CAP_MANIFEST_V1, json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")))

    if extra_tlvs:
        for (t, v) in extra_tlvs:
            tlvs.append(_tlv_pack(int(t), v))
    # If HMAC is requested, compute over ctx+TLVs(so far)+payload (excluding HMAC itself)
    tlv_bytes = b"".join(tlvs)
    ctx = ctx_hash64(cfg.space_id, cfg.model_id, cfg.pi_id, cfg.dim)
    if hmac_key is not None:
        # header without magic and without HMAC TLV
        header_wo_magic_wo_hmac = struct.pack(">Q", ctx) + tlv_bytes
        import hmac, hashlib
        tag = hmac.new(hmac_key, header_wo_magic_wo_hmac + payload, hashlib.sha256).digest()
        # value: alg_id(=1 for HS256) + tag(32)
        tlv_bytes += _tlv_pack(TLV.HMAC_V1, bytes([1]) + tag)
    # END marker
    tlv_bytes += _tlv_pack(TLV.END, b"")

    # Header
    header_wo_magic = struct.pack(">Q", ctx) + tlv_bytes
    # Assemble without CRC first
    body_no_crc = header_wo_magic + payload
    crc = crc16_ccitt(body_no_crc)
    blob = MAGIC + body_no_crc + struct.pack(">H", crc)
    return PackResult(blob=blob, header_len=len(MAGIC) + len(header_wo_magic), payload_len=len(payload))


@dataclass
class UnpackResult:
    mu: np.ndarray
    cfg: ConfigV1
    flags: Dict[str, int]
    ctx_hash64: int
    validate_ok: bool


def unpack_mu16(blob: bytes) -> UnpackResult:
    if not (isinstance(blob, (bytes, bytearray)) and len(blob) >= len(MAGIC) + 8 + 3 + 2):
        raise ValueError("blob too short or wrong type")
    if not blob.startswith(MAGIC):
        raise ValueError("bad magic/version for BIT blob")

    # Layout: MAGIC | ctx(8) | TLVs...END | payload | CRC16(2)
    p = len(MAGIC)
    ctx = int.from_bytes(blob[p : p + 8], byteorder="big", signed=False)
    p += 8

    cfg: Optional[ConfigV1] = None
    flags: Dict[str, int] = {}

    # parse TLVs
    end_found = False
    i = p
    while i + 3 <= len(blob):
        t, L = struct.unpack_from(">BH", blob, i)
        i += 3
        if t == TLV.END:
            end_found = True
            break
        if i + L > len(blob):
            raise ValueError("TLV extends past end of blob")
        v = blob[i : i + L]
        i += L
        if t == TLV.CONFIG_V1:
            j = json.loads(v.decode("utf-8"))
            cfg = ConfigV1(
                space_id=j["space_id"],
                model_id=j["model_id"],
                pi_id=j["pi_id"],
                dim=int(j["dim"]),
                kind=int(j["kind"]),
                delta_q16=int(j["delta_q16"]),
            )
        elif t == TLV.FLAGS_V1:
            flags = json.loads(v.decode("utf-8"))
        else:
            # ignore unknown TLVs for forward-compat
            pass
    if not end_found:
        raise ValueError("no TLV_END marker found")

    # payload starts at i, ends before CRC16
    if cfg is None:
        raise ValueError("missing CONFIG_V1 TLV")
    payload_len = cfg.dim * 2  # int16 * d
    crc_region_end = len(blob) - 2
    if i + payload_len != crc_region_end:
        # allow larger payloads but require exact for MU16
        raise ValueError("payload length mismatch for MU16")

    payload = blob[i : i + payload_len]
    q = np.frombuffer(payload, dtype=np.int16, count=cfg.dim)
    mu = _dequant_int16_to_mu(q, cfg.step())

    # Validate CRC
    want_crc = int.from_bytes(blob[-2:], byteorder="big", signed=False)
    got_crc = crc16_ccitt(blob[len(MAGIC) : -2])
    ok = (want_crc == got_crc)

    return UnpackResult(mu=mu.astype(np.float32), cfg=cfg, flags=flags, ctx_hash64=ctx, validate_ok=ok)


# --------------------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------------------

def split_header_payload(blob: bytes) -> Tuple[bytes, bytes]:
    """Return (header_bytes, payload_bytes) excluding CRC16.

    Header includes MAGIC, ctx_hash64, and TLVs up to and including TLV_END.
    Payload is the remaining bytes before the final 2-byte CRC.
    Raises on malformed blobs.
    """
    if not (isinstance(blob, (bytes, bytearray)) and len(blob) >= len(MAGIC) + 8 + 3 + 2):
        raise ValueError("blob too short or wrong type")
    if not blob.startswith(MAGIC):
        raise ValueError("bad magic/version for BIT blob")
    p = len(MAGIC) + 8  # skip magic + ctx
    n = len(blob)
    # parse TLVs to find END
    i = p
    end_found = False
    while i + 3 <= n - 2:  # leave space for CRC
        t, L = struct.unpack_from(">BH", blob, i)
        i += 3
        if t == TLV.END:
            end_found = True
            break
        if i + L > n - 2:
            raise ValueError("TLV extends past end of blob")
        i += L
    if not end_found:
        raise ValueError("no TLV_END marker found")
    # At this point, i points just after END's type+len (3 bytes). Header ends at i, payload starts at i.
    header = blob[:i]
    payload = blob[i : -2]  # after END to before CRC16
    return header, payload


def find_hmac_v1(header: bytes) -> Optional[bytes]:
    """Return HMAC_V1 value bytes if present in header, else None.
    The header must include MAGIC+ctx+TLVs up to END; this function scans TLVs.
    """
    if not header.startswith(MAGIC):
        raise ValueError("header must start with MAGIC")
    off = len(MAGIC) + 8
    for t, v in tlv_iter(header, offset=off):
        if t == TLV.HMAC_V1:
            return v
        if t == TLV.END:
            break
    return None


def verify_hmac_v1(blob: bytes, key: bytes) -> bool:
    """Verify HMAC_V1 TLV (HS256) if present. Returns True if present and valid.
    Raises on malformed structures. If not present, returns False.
    """
    header, payload = split_header_payload(blob)
    v = find_hmac_v1(header)
    if v is None:
        return False
    if len(v) != 1 + 32 or v[0] != 1:
        raise ValueError("unsupported or malformed HMAC_V1")
    tag = v[1:]
    # Recompute over ctx + TLVs excluding HMAC and excluding END, plus payload
    # Extract TLVs (from after ctx), skip HMAC, stop before END.
    off = len(MAGIC) + 8
    # Rebuild tlv bytes excluding HMAC and END
    rebuilt = bytearray()
    for t, tv in tlv_iter(header, offset=off):
        if t == TLV.HMAC_V1:
            continue
        if t == TLV.END:
            break
        rebuilt += struct.pack(">BH", int(t) & 0xFF, len(tv) & 0xFFFF)
        rebuilt += tv
    # ctx (8) + rebuilt tlvs
    header_wo_magic_wo_hmac = header[len(MAGIC):len(MAGIC)+8] + bytes(rebuilt)
    import hmac as _hmac, hashlib as _hashlib
    comp = _hmac.new(key, header_wo_magic_wo_hmac + payload, _hashlib.sha256).digest()
    return _hmac.compare_digest(tag, comp)

def validate(blob: bytes, expected_ctx: Optional[int] = None, expect_kind: Optional[int] = None) -> Tuple[bool, str]:
    try:
        up = unpack_mu16(blob)
    except Exception as e:
        return False, f"unpack error: {e}"
    if not up.validate_ok:
        return False, "crc mismatch"
    if expected_ctx is not None and up.ctx_hash64 != int(expected_ctx):
        return False, "ctx_hash64 mismatch"
    if expect_kind is not None and int(up.cfg.kind) != int(expect_kind):
        return False, "kind mismatch"
    # basic payload length already checked in unpack
    return True, "ok"


# --------------------------------------------------------------------------------------
# Utility: round-trip error for tests
# --------------------------------------------------------------------------------------

def roundtrip_error(mu: np.ndarray, cfg: ConfigV1) -> float:
    pr = pack_mu16(mu, cfg)
    up = unpack_mu16(pr.blob)
    return float(np.linalg.norm(mu.astype(np.float32) - up.mu))


# --------------------------------------------------------------------------------------
# Drift Beacon TLVs: CALIB_STATS_V1 (binary), RESULTS_V1 (JSON)
# --------------------------------------------------------------------------------------

def encode_calib_stats_v1(mu: np.ndarray, Sigma: np.ndarray, W: float, t0: int, t1: int) -> bytes:
    """Encode calibration stats as:
    [dim(uint32)] [W(float64)] [t0(int64)] [t1(int64)] [mu(float32[d])] [Sigma_upper(float32[d*(d+1)/2])]
    Big-endian numeric headers; arrays in native float32 order.
    """
    mu = np.asarray(mu, dtype=np.float32).reshape(-1)
    d = int(mu.size)
    Sigma = np.asarray(Sigma, dtype=np.float32).reshape(d, d)
    iu = np.triu_indices(d)
    Su = Sigma[iu].astype(np.float32, copy=False)
    hdr = struct.pack(">Idqq", d & 0xFFFFFFFF, float(W), int(t0), int(t1))
    return hdr + mu.tobytes(order="C") + Su.tobytes(order="C")


def decode_calib_stats_v1(buf: bytes) -> Dict[str, object]:
    if len(buf) < struct.calcsize(">Idqq"):
        raise ValueError("CALIB_STATS_V1 too short")
    d, W, t0, t1 = struct.unpack_from(">Idqq", buf, 0)
    d = int(d)
    off = struct.calcsize(">Idqq")
    need_mu = d * 4
    need_Su = (d * (d + 1) // 2) * 4
    if len(buf) != off + need_mu + need_Su:
        raise ValueError("CALIB_STATS_V1 length mismatch")
    mu = np.frombuffer(buf, dtype=np.float32, count=d, offset=off)
    off += need_mu
    Su = np.frombuffer(buf, dtype=np.float32, count=(d * (d + 1)) // 2, offset=off)
    Sigma = np.zeros((d, d), dtype=np.float32)
    iu = np.triu_indices(d)
    Sigma[iu] = Su
    Sigma[(iu[1], iu[0])] = Su  # mirror to lower
    return {"dim": d, "W": float(W), "t0": int(t0), "t1": int(t1), "mu": mu.copy(), "Sigma": Sigma}


def encode_results_v1(results: Dict[str, object]) -> bytes:
    return json.dumps(results, sort_keys=True, separators=(",", ":")).encode("utf-8")


def decode_results_v1(buf: bytes) -> Dict[str, object]:
    return json.loads(buf.decode("utf-8"))
