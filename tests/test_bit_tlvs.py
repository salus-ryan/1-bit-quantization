import os
import json
import struct
import subprocess
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from braille_quant.io.bit import (
    ConfigV1,
    Kind,
    pack_mu16,
    unpack_mu16,
    split_header_payload,
    tlv_iter,
    TLV,
    encode_calib_stats_v1,
    decode_calib_stats_v1,
    encode_results_v1,
    decode_results_v1,
    verify_hmac_v1,
)


class TestBITTLVs(unittest.TestCase):
    def setUp(self):
        self.tmp = Path('out/tests')
        self.tmp.mkdir(parents=True, exist_ok=True)

    def test_pack_unpack_mu16_roundtrip(self):
        d = 64
        mu = np.random.default_rng(0).standard_normal(d).astype(np.float32)
        cfg = ConfigV1(space_id='space', model_id='model', pi_id='pi', dim=d, kind=int(Kind.MU16), delta_q16=1024)
        pr = pack_mu16(mu, cfg)
        up = unpack_mu16(pr.blob)
        self.assertEqual(up.cfg.dim, d)
        self.assertEqual(int(up.cfg.kind), int(Kind.MU16))
        self.assertEqual(len(up.mu), d)
        # coarse bound on error (step ~ 1/64 -> err < ~0.02*sqrt(d))
        self.assertLess(np.linalg.norm(mu - up.mu), 0.02 * np.sqrt(d) * 3)

    def test_extra_tlvs_encode_decode(self):
        d = 8
        mu = np.zeros(d, dtype=np.float32)
        Sigma = np.eye(d, dtype=np.float32)
        W, t0, t1 = 123.0, 1, 2
        stats = encode_calib_stats_v1(mu, Sigma, W, t0, t1)
        results_dict = {"W": 10, "ok": True}
        results = encode_results_v1(results_dict)
        cfg = ConfigV1(space_id='s', model_id='m', pi_id='p', dim=d, kind=int(Kind.MU16), delta_q16=1024)
        pr = pack_mu16(mu, cfg, extra_tlvs=((int(TLV.CALIB_STATS_V1), stats),(int(TLV.RESULTS_V1), results)))
        header, _ = split_header_payload(pr.blob)
        off = 12
        got_stats = got_results = False
        for t, v in tlv_iter(header, offset=off):
            if t == TLV.CALIB_STATS_V1:
                dec = decode_calib_stats_v1(v)
                self.assertEqual(dec['dim'], d)
                got_stats = True
            elif t == TLV.RESULTS_V1:
                dec = decode_results_v1(v)
                self.assertEqual(dec['W'], 10)
                self.assertTrue(dec['ok'])
                got_results = True
        self.assertTrue(got_stats and got_results)

    def test_split_header_payload_and_tlv_iter(self):
        d = 4
        mu = np.arange(d, dtype=np.float32)
        cfg = ConfigV1(space_id='s', model_id='m', pi_id='p', dim=d, kind=int(Kind.MU16), delta_q16=1024)
        pr = pack_mu16(mu, cfg, extra_tlvs=((int(TLV.RESULTS_V1), encode_results_v1({"a":1})),))
        header, payload = split_header_payload(pr.blob)
        self.assertGreater(len(header), 12)
        self.assertEqual(len(payload), d*2)  # int16 payload
        off = 12
        seen_end = False
        for t, v in tlv_iter(header, offset=off):
            if t == TLV.END:
                seen_end = True
                break
        self.assertTrue(seen_end)

    def test_drift_beacon_cli_end_to_end(self):
        # prepare window and matching ref
        d = 32
        X = np.random.default_rng(7).standard_normal((128, d)).astype(np.float32)
        mat_p = self.tmp / 'win.npy'; np.save(mat_p, X)
        ref_mu = X.mean(axis=0).astype(np.float32)
        ref_mu_p = self.tmp / 'ref_mu.npy'; np.save(ref_mu_p, ref_mu)
        out_bit = self.tmp / 'beacon.bit'
        cmd = [sys.executable, 'tools/drift_beacon.py', str(mat_p), str(out_bit), 'space','model','pi','--ref_mu', str(ref_mu_p)]
        env = os.environ.copy(); env['PYTHONPATH'] = '.'
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        self.assertEqual(r.returncode, 0, msg=r.stderr)
        blob = out_bit.read_bytes()
        header,_ = split_header_payload(blob)
        off=12; found_res=False; found_stats=False
        for t,v in tlv_iter(header, offset=off):
            if t == TLV.RESULTS_V1:
                res = decode_results_v1(v)
                self.assertIn('SDS', res)
                self.assertIn('tr_Sigma', res)
                found_res=True
            elif t == TLV.CALIB_STATS_V1:
                st = decode_calib_stats_v1(v)
                self.assertEqual(st['dim'], d)
                found_stats=True
        self.assertTrue(found_res and found_stats)

    def test_hmac_sign_and_verify(self):
        d = 16
        mu = np.random.default_rng(123).standard_normal(d).astype(np.float32)
        cfg = ConfigV1(space_id='s', model_id='m', pi_id='p', dim=d, kind=int(Kind.MU16), delta_q16=1024)
        key = os.urandom(32)
        pr = pack_mu16(mu, cfg, hmac_key=key)
        self.assertTrue(verify_hmac_v1(pr.blob, key))
        # Tamper payload: flip a byte
        blob = bytearray(pr.blob)
        if len(blob) > 20:
            blob[-3] ^= 0xFF
        self.assertFalse(verify_hmac_v1(bytes(blob), key))

    def test_verify_cli_hmac(self):
        d = 12
        mu = np.random.default_rng(7).standard_normal(d).astype(np.float32)
        cfg = ConfigV1(space_id='sp', model_id='mo', pi_id='pi', dim=d, kind=int(Kind.MU16), delta_q16=1024)
        key = os.urandom(32)
        pr = pack_mu16(mu, cfg, hmac_key=key)
        p = self.tmp / 'signed.bit'
        p.write_bytes(pr.blob)
        key_hex = key.hex()
        cmd = [sys.executable, 'tools/verify_bit.py', str(p), '--hmac_key_hex', key_hex]
        env = os.environ.copy(); env['PYTHONPATH'] = '.'
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        self.assertEqual(r.returncode, 0, msg=r.stderr)
        out = json.loads(r.stdout.strip())
        self.assertTrue(out.get('crc_ok'))
        self.assertTrue(out.get('hmac_ok'))
        # Wrong key
        bad = os.urandom(32).hex()
        r2 = subprocess.run([sys.executable, 'tools/verify_bit.py', str(p), '--hmac_key_hex', bad], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        self.assertEqual(r2.returncode, 0, msg=r2.stderr)
        out2 = json.loads(r2.stdout.strip())
        self.assertFalse(out2.get('hmac_ok'))


if __name__ == '__main__':
    unittest.main()
