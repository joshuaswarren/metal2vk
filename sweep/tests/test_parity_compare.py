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


def _f32(xs):
    """f32 compares actual float arrays; only bf16 arrives as uint16 bits."""
    return np.asarray(xs, dtype=np.float32)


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
        self.assertEqual(pc.compare("f32", _f32(got), _f32(want))["status"],
                         "match")

    def test_a_nan_on_one_side_only_is_a_difference(self):
        want = np.array([1.0, 2.0], dtype=np.float32)
        got = np.array([1.0, np.nan], dtype=np.float32)
        r = pc.compare("f32", _f32(got), _f32(want))
        self.assertEqual(r["status"], "mismatch")
        self.assertEqual(r["n_nan"], 1)

    def test_nan_on_both_sides_is_skipped(self):
        want = np.array([np.nan, 2.0], dtype=np.float32)
        got = np.array([np.nan, 2.0], dtype=np.float32)
        r = pc.compare("f32", _f32(got), _f32(want))
        self.assertEqual(r["status"], "match")
        self.assertEqual(r["n_nan"], 0)

    def test_unequal_infinities_are_a_difference_and_equal_ones_match(self):
        want = np.array([np.inf, -np.inf], dtype=np.float32)
        got = np.array([-np.inf, -np.inf], dtype=np.float32)
        self.assertEqual(pc.compare("f32", _f32(got), _f32(want))["status"],
                         "mismatch")
        self.assertEqual(pc.compare("f32", _f32(want), _f32(want))["status"],
                         "match")

    def test_a_distant_mismatch_reported_at_its_index(self):
        want = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        got = np.array([1.0, 2.0, 9.0], dtype=np.float32)
        r = pc.compare("f32", _f32(got), _f32(want))
        self.assertEqual(r["status"], "mismatch")
        self.assertEqual(r["first"], 2)
        self.assertTrue(float(r["max_abs"]) > 1.0)


if __name__ == "__main__":
    unittest.main()


# parity_compare.poison_bytes: every dtype code parity_common registers must
# have a poison pattern, and the fill must be exactly the buffer's size --
# POISON named only four of the six DTYPES codes, so an f16 or i64 output spec
# raised KeyError mid-sweep and killed the whole run (results are written at
# the end), and `unit * (size // len(unit))` could return a buffer shorter
# than the kernel's output.

spec = importlib.util.spec_from_file_location(
    "parity_compare", HERE.parent / "parity_compare.py")
pcmp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pcmp)


class PoisonBytes(unittest.TestCase):
    def test_every_dtype_code_has_a_poison_pattern(self):
        for code in pc.DTYPES:
            self.assertIn(code, pcmp.POISON, code)

    def test_poison_bytes_is_exactly_the_output_size(self):
        self.assertEqual(len(pcmp.poison_bytes("f32", (3,))), 12)
        self.assertEqual(pcmp.poison_bytes("bf16", (1,)), b"\xc1\x7f")
        self.assertEqual(len(pcmp.poison_bytes("i64", (5,))), 40)
        self.assertEqual(len(pcmp.poison_bytes("f16", (7,))), 14)

    def test_f16_and_i64_outputs_do_not_raise(self):
        # Previously KeyError: both are valid DTYPES codes (i64 is already an
        # input spec code) but had no POISON entry.
        self.assertEqual(pcmp.poison_bytes("f16", (2,)), b"\xff\x7f" * 2)
        self.assertTrue(pcmp.poison_bytes("i64", (1,)).startswith(b"\xde\xc0"))
