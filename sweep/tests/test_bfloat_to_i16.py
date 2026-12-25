"""sweep/bfloat_to_i16.py rewrites or refuses every bfloat conversion; it never emits malformed IR.

Two conversion shapes used to fall through the specific handlers into the generic
`bfloat` -> `i16` respell, and produced text no LLVM parser accepts:

  fpext bfloat %x to double   ->  `fpext i16 %x to double`  (i16 is no float type)
  fptrunc double %x to bfloat ->  `fptrunc double %x to i16` (i16 is no float type)

(A `bitcast bfloat %x to i16` respelled to `bitcast i16 %x to i16` — a same-type
bitcast, which IS valid LLVM — but the pass still prefers an `or` with zero to keep
the value's name without a degenerate no-op cast.)

The double conversions now ride the pass's model (bfloat widens exactly to float, a
further fpext reaches double losslessly; a double narrows through float), a same-width
bitcast to or from i16 becomes an `or` with zero that keeps the value's name, and a
conversion the pass still cannot express dies loudly instead of being silently
retyped.
"""
import importlib.util
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("bfloat_to_i16", HERE.parent / "bfloat_to_i16.py")
pass_ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pass_)

HEAD = """target triple = "spir64-unknown-unknown"
target datalayout = "e-p:64:64-G1"

define spir_kernel void @k(bfloat %x, double %d, i16 %v, ptr addrspace(1) %out) {
"""

TAIL = """  ret void
"""


def rewrite(body):
    """The module body through the pass; the pass rewrites the file in place."""
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "m.ll"
        p.write_text(HEAD + body + TAIL)
        argv, sys.argv = sys.argv, ["bfloat_to_i16.py", str(p)]
        try:
            pass_.main()
        finally:
            sys.argv = argv
        return p.read_text()


class DoubleConversions(unittest.TestCase):
    def test_fpext_bfloat_to_double_widens_through_float(self):
        out = rewrite("  %w = fpext bfloat %x to double\n")
        # bf16 -> f32 exact (zext/shl/bitcast), then one fpext to double
        self.assertIn("%wwwa = zext i16 %x to i32", out)
        self.assertIn("%wwwb = shl i32 %wwwa, 16", out)
        self.assertIn("%ww = bitcast i32 %wwwb to float", out)
        self.assertIn("%w = fpext float %ww to double", out)
        self.assertNotIn("i16 %x to double", out)
        self.assertNotIn("bfloat", out)

    def test_fpext_bfloat_to_double_with_a_numbered_destination(self):
        # Release clang discards value names, so destinations arrive numbered:
        # the float widening step must still be a letter-first name or LLVM's
        # lexer reads `%7w` as value 7 followed by a stray `w`.
        out = rewrite("  %7 = fpext bfloat %6 to double\n")
        self.assertIn("%w7 = bitcast i32 %ww7b to float", out)
        self.assertIn("%7 = fpext float %w7 to double", out)
        self.assertNotIn("%7w", out)
        self.assertNotIn("bfloat", out)

    def test_fpext_bfloat_vector_to_double_vector(self):
        out = rewrite("  %w = fpext <2 x bfloat> %x to <2 x double>\n")
        self.assertIn("%ww = bitcast <2 x i32> %wwwb to <2 x float>", out)
        self.assertIn("%w = fpext <2 x float> %ww to <2 x double>", out)
        self.assertNotIn("bfloat", out)

    def test_fptrunc_double_to_bfloat_narrows_through_float(self):
        out = rewrite("  %b = fptrunc double %d to bfloat\n")
        self.assertIn("%dt1 = fptrunc double %d to float", out)
        self.assertIn("%nbu = bitcast float %dt1 to i32", out)
        self.assertIn("%nbb = trunc i32 %nbt to i16", out)
        self.assertNotIn("fptrunc double %d to i16", out)
        self.assertNotIn("bfloat", out)

    def test_fptrunc_double_to_bfloat_vector(self):
        out = rewrite("  %b = fptrunc <4 x double> %d to <4 x bfloat>\n")
        self.assertIn("%dt1 = fptrunc <4 x double> %d to <4 x float>", out)
        self.assertIn("%nbb = trunc <4 x i32> %nbt to <4 x i16>", out)
        self.assertNotIn("bfloat", out)


class SameWidthBitcast(unittest.TestCase):
    def test_bitcast_bfloat_to_i16_becomes_a_copy(self):
        out = rewrite("  %i = bitcast bfloat %x to i16\n")
        self.assertIn("%i = or i16 %x, 0", out)
        self.assertNotIn("bitcast", out)
        self.assertNotIn("bfloat", out)

    def test_bitcast_i16_to_bfloat_becomes_a_copy(self):
        out = rewrite("  %b = bitcast i16 %v to bfloat\n")
        self.assertIn("%b = or i16 %v, 0", out)
        self.assertNotIn("bitcast", out)
        self.assertNotIn("bfloat", out)

    def test_bitcast_bfloat_vector_to_i16_vector_becomes_a_copy(self):
        out = rewrite("  %i = bitcast <4 x bfloat> %x to <4 x i16>\n")
        self.assertIn("%i = or <4 x i16> %x, zeroinitializer", out)
        self.assertNotIn("bitcast", out)

    def test_bitcast_bfloat_constant_to_i16_respells_the_constant(self):
        out = rewrite("  %i = bitcast bfloat 0xH3F80 to i16\n")
        self.assertIn("%i = or i16 16256, 0", out)

    def test_a_widening_bitcast_still_respells(self):
        out = rewrite("  %w = bitcast <4 x bfloat> %x to i64\n")
        self.assertIn("%w = bitcast <4 x i16> %x to i64", out)
        self.assertNotIn("bfloat", out)


class LoudFailure(unittest.TestCase):
    def test_a_lane_mismatch_dies(self):
        with self.assertRaises(SystemExit):
            rewrite("  %w = fpext <4 x bfloat> %x to <2 x float>\n")

    def test_an_unhandled_conversion_dies(self):
        with self.assertRaises(SystemExit):
            rewrite("  %w = fpext bfloat %x to fp128\n")


class Unchanged(unittest.TestCase):
    def test_fpext_bfloat_to_float_still_widens(self):
        out = rewrite("  %w = fpext bfloat %x to float\n")
        self.assertIn("%wwa = zext i16 %x to i32", out)
        self.assertIn("%w = bitcast i32 %wwb to float", out)


if __name__ == "__main__":
    unittest.main()
