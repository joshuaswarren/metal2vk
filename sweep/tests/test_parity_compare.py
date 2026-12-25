"""parity_common.compare's verdicts: integers exactly, floats by relative
tolerance, NaN/inf edges judged fail-closed. Pure numpy; no compiler, no GPU."""

import importlib.util
import pathlib
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "parity_common", HERE.parent / "parity_common.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)


def _f32_bits(xs):
    return np.asarray(xs, dtype=np.float32).view(np.uint32)


def _bf16_bits(xs):
    return pc.bf16_round(np.asarray(xs, dtype=np.float32))


class Compare(unittest.TestCase):
    def test_integers_compare_exactly(self):
        got = np.array([1, 2, 3], dtype=np.uint32)
        self.assertEqual(pc.compare("u32", got, got.copy())["status"], "match")
        r = pc.compare("u32", got, np.array([1, 9, 3], dtype=np.uint32))
        self.assertEqual(r["status"], "mismatch")
        self.assertEqual(r["first"], 1)
        self.assertEqual(r["n_diff"], 1)

    def test_floats_pass_within_tolerance(self):
        want = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        got = want * (1.0 + 1e-7)
        self.assertEqual(pc.compare("f32", _f32_bits(got), _f32_bits(want))["status"],
                         "match")

    def test_a_nan_on_one_side_only_is_a_difference(self):
        want = np.array([1.0, 2.0], dtype=np.float32)
        got = np.array([1.0, np.nan], dtype=np.float32)
        r = pc.compare("f32", _f32_bits(got), _f32_bits(want))
        self.assertEqual(r["status"], "mismatch")
        self.assertEqual(r["n_nan"], 1)

    def test_nan_on_both_sides_is_skipped(self):
        want = np.array([np.nan, 2.0], dtype=np.float32)
        got = np.array([np.nan, 2.0], dtype=np.float32)
        r = pc.compare("f32", _f32_bits(got), _f32_bits(want))
        self.assertEqual(r["status"], "match")
        self.assertEqual(r["n_nan"], 0)

    def test_unequal_infinities_are_a_difference_and_equal_ones_match(self):
        want = np.array([np.inf, -np.inf], dtype=np.float32)
        got = np.array([-np.inf, -np.inf], dtype=np.float32)
        self.assertEqual(pc.compare("f32", _f32_bits(got), _f32_bits(want))["status"],
                         "mismatch")
        self.assertEqual(pc.compare("f32", _f32_bits(want), _f32_bits(want))["status"],
                         "match")

    def test_a_distant_mismatch_reported_at_its_index(self):
        want = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        got = np.array([1.0, 2.0, 9.0], dtype=np.float32)
        r = pc.compare("f32", _f32_bits(got), _f32_bits(want))
        self.assertEqual(r["status"], "mismatch")
        self.assertEqual(r["first"], 2)
        self.assertTrue(float(r["max_abs"]) > 1.0)


if __name__ == "__main__":
    unittest.main()
