"""CPU-only unit tests for scripts/convert_mxfp8.py (run: python scripts/test_mxfp8.py)."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_mxfp8 as mx


class E4M3CodecTests(unittest.TestCase):
    def test_known_decode_values(self):
        self.assertEqual(float(mx.FP8_E4M3_LUT[0x00]), 0.0)
        self.assertEqual(float(mx.FP8_E4M3_LUT[0x38]), 1.0)
        self.assertEqual(float(mx.FP8_E4M3_LUT[0xB8]), -1.0)
        self.assertEqual(float(mx.FP8_E4M3_LUT[0x01]), 2.0 ** -9)
        self.assertEqual(float(mx.FP8_E4M3_LUT[0x7E]), 448.0)
        self.assertEqual(float(mx.FP8_E4M3_LUT[0xFE]), -448.0)
        self.assertTrue(math.isnan(float(mx.FP8_E4M3_LUT[0x7F])))
        self.assertTrue(math.isnan(float(mx.FP8_E4M3_LUT[0xFF])))

    def test_encoder_roundtrips_all_finite_codes(self):
        codes = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)
        values = mx.FP8_E4M3_LUT[codes]
        encoded = mx.encode_e4m3_rn_sat(values)
        self.assertEqual(encoded.tolist(), codes.tolist())

    def test_encoder_ties_to_even_and_saturation(self):
        mids = mx.E4M3_MIDS
        n = len(mids)
        expected = np.array([i if (i % 2 == 0) else i + 1 for i in range(n)], dtype=np.uint8)
        got = mx.encode_e4m3_rn_sat(mids)
        self.assertEqual(got.tolist(), expected.tolist())
        # Negative midpoints choose the negative of the same magnitude code.
        got_neg = mx.encode_e4m3_rn_sat(-mids)
        self.assertEqual(got_neg.tolist(), (expected | np.uint8(0x80)).tolist())
        sat = mx.encode_e4m3_rn_sat(np.array([448.0, 449.0, 1e30, -1e30], dtype=np.float32))
        self.assertEqual(sat.tolist(), [0x7E, 0x7E, 0x7E, 0xFE])
        # Adjacent float values just below/above a midpoint pick lower/upper.
        v = np.float32(mids[2])
        below = np.nextafter(v, np.float32(-np.inf))
        above = np.nextafter(v, np.float32(np.inf))
        self.assertEqual(mx.encode_e4m3_rn_sat(np.array([below, above])).tolist(), [2, 3])

    def test_encoder_rejects_nonfinite(self):
        for bad in (np.nan, np.inf, -np.inf):
            with self.assertRaises(mx.ConversionError):
                mx.encode_e4m3_rn_sat(np.array([bad], dtype=np.float32))


class Mxfp8QuantizeTests(unittest.TestCase):
    def test_known_blocks(self):
        deq = np.zeros((5, 32), dtype=np.float32)
        deq[1, :] = 1.0
        deq[2, :] = -1.0
        deq[3, :] = 448.0
        deq[4, :] = 1e-30
        codes, scales, metrics = mx.quantize_mxfp8_rows(deq)
        self.assertEqual(scales[:, 0].tolist(), [105, 119, 119, 127, 105])
        self.assertEqual(codes[0].tolist(), [0x00] * 32)
        self.assertEqual(codes[1].tolist(), [0x78] * 32)  # 1.0 / 2^-8 = 256 -> 0x78
        self.assertEqual(codes[2].tolist(), [0xF8] * 32)
        self.assertEqual(codes[3].tolist(), [0x7E] * 32)  # 448 / 1.0
        self.assertEqual(codes[4].tolist(), [0x00] * 32)
        self.assertEqual(metrics["elements"], 5 * 32)
        self.assertEqual(metrics["blocks"], 5)
        self.assertEqual(metrics["zero_blocks"], 1)  # row 0 only (row 4 has amax=1e-30)
        self.assertFalse(np.any(scales == 255))
        self.assertFalse(np.any((codes & 0x7F) == 0x7F))

    def test_random_blocks_match_scalar_reference(self):
        rng = np.random.default_rng(20261219)
        rows, K = 9, 128
        # Mix signed log-normal magnitudes, zeros, and tiny values.
        vals = rng.standard_normal((rows, K)).astype(np.float32)
        exponents = rng.integers(-8, 9, size=(rows, K // 32, 1)).astype(np.float32)
        vals = (vals.reshape(rows, K // 32, 32) * np.exp2(exponents)).reshape(rows, K)
        vals[0, :32] = 0.0
        vals[1, 32:64] = 0.0
        codes, scales, metrics = mx.quantize_mxfp8_rows(vals)
        ref_codes, ref_scales = mx._reference_quantize_rows_scalar(vals)
        self.assertEqual(codes.tobytes(), ref_codes)
        self.assertEqual(scales.tobytes(), ref_scales)
        self.assertEqual(metrics["blocks"], rows * (K // 32))
        self.assertGreater(metrics["sse"], 0.0)
        self.assertGreaterEqual(metrics["max_abs_error"], 0.0)
        # Reconstructed values are finite and within one E4M3 RN half-step
        # (<= 6.25% for 3 mantissa bits) above each block's amax.
        recon = mx.FP8_E4M3_LUT[codes].reshape(rows, K // 32, 32) * (
            np.ldexp(1.0, scales.astype(np.int32) - 127).astype(np.float32)[:, :, None]
        )
        self.assertTrue(np.isfinite(recon).all())
        self.assertLessEqual(float(np.max(np.abs(recon))), float(np.max(np.abs(vals))) * 1.07 + 1e-3)

    def test_geometry_and_nonfinite_rejected(self):
        with self.assertRaises(mx.ConversionError):
            mx.quantize_mxfp8_rows(np.zeros((2, 48), dtype=np.float32))
        with self.assertRaises(mx.ConversionError):
            mx.quantize_mxfp8_rows(np.zeros((0, 32), dtype=np.float32))
        with self.assertRaises(mx.ConversionError):
            mx.quantize_mxfp8_rows(np.full((2, 32), np.nan, dtype=np.float32))

    def test_scale_rule_is_ceiling_power_of_two(self):
        # amax = 448*3 = 1344 -> ratio 3; ceil_pow2(3) = 4 => scale byte 129.
        deq = np.full((1, 32), 1344.0, dtype=np.float32)
        codes, scales, _ = mx.quantize_mxfp8_rows(deq)
        self.assertEqual(int(scales[0, 0]), 129)
        # 1344 / 4 = 336 -> E4M3 code for 336: exp 15? 336 = 1.3125*2^8, mant=2.5? Let's
        # check against scalar reference instead of hardcoding an approximate code.
        ref_codes, ref_scales = mx._reference_quantize_rows_scalar(deq)
        self.assertEqual(codes.tobytes(), ref_codes)
        self.assertEqual(scales.tobytes(), ref_scales)


class ConverterSelfTest(unittest.TestCase):
    def test_self_test_mode(self):
        self.assertEqual(mx.main(["--self-test"]), 0)

    def test_self_test_rejects_paths(self):
        with self.assertRaises(SystemExit) as ctx:
            mx.main(["--self-test", "src"])
        self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
