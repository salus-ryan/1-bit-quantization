from __future__ import annotations

import argparse
import binascii
import json
from pathlib import Path

from braille_quant.io.bit import validate, verify_hmac_v1


def main():
    ap = argparse.ArgumentParser(description="Verify BIT blob CRC and optional HMAC (HS256)")
    ap.add_argument("bit_path", type=Path, help="Path to .bit blob")
    ap.add_argument("--ctx", type=str, default=None, help="Expected ctx_hash64 hex (e.g., 0123abcd...)")
    ap.add_argument("--kind", type=int, default=None, help="Expected kind int")
    ap.add_argument("--hmac_key_hex", type=str, default=None, help="HMAC key as hex string")
    args = ap.parse_args()

    blob = args.bit_path.read_bytes()
    expected_ctx = int(args.ctx, 16) if args.ctx else None
    ok_crc, msg = validate(blob, expected_ctx=expected_ctx, expect_kind=args.kind)

    out = {"crc_ok": ok_crc, "crc_msg": msg}

    if args.hmac_key_hex:
        key = binascii.unhexlify(args.hmac_key_hex.strip())
        try:
            ok_hmac = verify_hmac_v1(blob, key)
            out["hmac_present"] = True
            out["hmac_ok"] = bool(ok_hmac)
        except Exception as e:
            out["hmac_present"] = True
            out["hmac_ok"] = False
            out["hmac_err"] = str(e)
    else:
        out["hmac_present"] = False

    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
