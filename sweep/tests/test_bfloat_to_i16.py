"""sweep/bfloat_to_i16.py rewrites or refuses every bfloat conversion; it never emits malformed IR.

Three conversion shapes used to fall through the specific handlers into the generic
`bfloat` -> `i16` respell, and each produced text no LLVM parser accepts:

  fpext bfloat %x to double   ->  `fpext i16 %x to double`  (i16 is no float type)
  fptrunc double %x to bfloat ->  `fptrunc double %x to i16` (i16 is no float type)
  bitcast bfloat %x to i16    ->  `bitcast i16 %x to i16`   (a same-type bitcast)

The double conversions now ride the pass's model (bfloat widens exactly to float, a
further fpext reaches double losslessly; a double narrows through float), a same-width
bitcast to or from i16 becomes an `or` with zero that keeps the value's name, and a
conversion the pass still cannot express dies loudly instead of being silently
retyped.
"""
import importlib.util
import math
import os
import pathlib
import shutil
import struct
import subprocess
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
        self.assertIn("%wfwwa = zext i16 %x to i32", out)
        self.assertIn("%wfwwb = shl i32 %wfwwa, 16", out)
        self.assertIn("%fww = bitcast i32 %wfwwb to float", out)
        self.assertIn("%w = fpext float %fww to double", out)
        self.assertNotIn("i16 %x to double", out)
        self.assertNotIn("bfloat", out)

    def test_fpext_bfloat_vector_to_double_vector(self):
        out = rewrite("  %w = fpext <2 x bfloat> %x to <2 x double>\n")
        self.assertIn("%fww = bitcast <2 x i32> %wfwwb to <2 x float>", out)
        self.assertIn("%w = fpext <2 x float> %fww to <2 x double>", out)
        self.assertNotIn("bfloat", out)

    def test_a_numbered_destination_names_its_float_step_letter_first(self):
        # LLVM's lexer reads a name that starts with a digit as a value number,
        # so the float step for destination %7 must not be %7w
        out = rewrite("  %7 = fpext bfloat %6 to double\n")
        self.assertIn("%wf7wa = zext i16 %6 to i32", out)
        self.assertIn("%7 = fpext float %f7w to double", out)
        self.assertNotIn("%7w", out)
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

    def test_a_same_width_bfloat_bitcast_keeps_the_cast(self):
        # CastInst::castIsValid accepts any two non-pointer types of equal
        # width, the same type included, so the respelled i16->i16 cast stays
        out = rewrite("  %w = bitcast bfloat %x to bfloat\n")
        self.assertIn("%w = bitcast i16 %x to i16", out)
        self.assertNotIn("bfloat", out)


class BareIntegerConstants(unittest.TestCase):
    def test_reduce_min_identity_and_nan_keep_their_bits(self):
        # LLVM 22 prints these constants as 0xR in the small-row reduction loop.
        out = rewrite("  %p = phi bfloat [ 0xR7F80, %a ], [ 0xR7FFF, %b ]\n"
                      "  %s = select i1 %c, bfloat %p, bfloat 0xRFF80\n")
        self.assertIn("phi i16 [ 32640, %a ], [ 32767, %b ]", out)
        self.assertIn("select i1 %c, i16 %p, i16 65408", out)

    def test_a_phi_incoming_integer_spelling_keeps_the_float_value(self):
        # clang 23 spells a float constant as a bare integer in the type-less
        # phi incoming position: `[ 1, %a ]` is the float 1.0 (bf16 0x3F80),
        # `-0` is -0.0 (0x8000). A bfloat phi reaches respell_phi already
        # spelled i16, where the literal is a valid integer but the wrong
        # value: 1.0 used to come back as the subnormal bit pattern 0x0001.
        out = rewrite("  %p = phi bfloat [ 1, %a ], [ -0, %b ], [ %x, %c ]\n")
        self.assertIn("phi i16 [ 16256, %a ], [ 32768, %b ], [ %x, %c ]", out)
        self.assertNotIn("bfloat", out)

    def test_a_typed_bare_integer_is_the_float_value(self):
        # the same clang 23 spelling in a typed operand position:
        # `bfloat 1` is the float 1.0, i16 bits 0x3F80 = 16256
        out = rewrite("  %s = select i1 %c, bfloat 1, bfloat %x\n")
        self.assertIn("select i1 %c, i16 16256, i16 %x", out)
        self.assertNotIn("bfloat", out)

    def test_an_integer_phi_incoming_is_untouched(self):
        # a phi that was always i16 keeps its integer literal: the respell
        # only applies while the phi type is still spelled bfloat
        out = rewrite("  %p = phi i16 [ 1, %a ], [ %v, %b ]\n  %w = fpext bfloat %x to float\n")
        self.assertIn("phi i16 [ 1, %a ]", out)

    def test_a_typed_decimal_constant_keeps_the_decimal_spelling(self):
        # `bfloat 1.000000e+00` is already the float spelling; the bare-integer
        # respell once took the `1` as an integer and the line read `i16
        # 16256.000000e+00`, which the decimal pass then converted a second time
        # to the bits of 16256.0 (w71's report).
        out = rewrite("  %s = select i1 %c, bfloat 1.000000e+00, bfloat %x\n")
        self.assertIn("select i1 %c, i16 16256, i16 %x", out)
        self.assertNotIn("bfloat", out)

    def test_a_typed_decimal_with_exponent_and_minus_sign(self):
        # `bfloat -2.500000e+00` is -2.5, i16 bits 0xC020 = 49184; the integer
        # respell once took the `-2` and the sign plus fraction were lost.
        out = rewrite("  %s = select i1 %c, bfloat -2.500000e+00, bfloat %x\n")
        self.assertIn("select i1 %c, i16 49184, i16 %x", out)
        self.assertNotIn("bfloat", out)

    def test_a_typed_plain_decimal_constant(self):
        # `bfloat 1.5` (no exponent) is 1.5, i16 bits 0x3FC0 = 16320
        out = rewrite("  %s = select i1 %c, bfloat 1.5, bfloat %x\n")
        self.assertIn("select i1 %c, i16 16320, i16 %x", out)
        self.assertNotIn("bfloat", out)


class ModuleImport(unittest.TestCase):
    def test_import_does_not_run_the_pass(self):
        # the pass used to end in a bare main(), so importing it under a test
        # runner executed the pass against the runner's argv and exited
        spec = importlib.util.spec_from_file_location(
            "bfloat_guard", pathlib.Path(__file__).parent.parent / "bfloat_to_i16.py")
        mod = importlib.util.module_from_spec(spec)
        argv, sys.argv = sys.argv, ["bfloat_to_i16.py"]
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.argv = argv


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


def rewrite_module(text):
    """Rewrite a full LLVM IR module through the pass."""
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "m.ll"
        p.write_text(text)
        argv, sys.argv = sys.argv, ["bfloat_to_i16.py", str(p)]
        try:
            pass_.main()
        finally:
            sys.argv = argv
        return p.read_text()


class BitwiseSignOps(unittest.TestCase):
    def test_fneg_bfloat_scalar_and_vector_lower_to_single_xor(self):
        out = rewrite("  %y = fneg bfloat %x\n  %z = fneg nsz <4 x bfloat> %v4\n")
        self.assertIn("%y = xor i16 %x, 32768", out)
        self.assertIn("%z = xor <4 x i16> %v4, <i16 32768, i16 32768, i16 32768, i16 32768>", out)
        for bad in ("fneg", "bitcast", "zext", "shl", "select", "bfloat"):
            self.assertNotIn(bad, out)

    def test_llvm_fabs_bf16_scalar_and_vector_lower_to_single_and_and_drop_decl(self):
        mod = """target triple = "spir64-unknown-unknown"
target datalayout = "e-p:64:64-G1"

declare bfloat @llvm.fabs.bf16(bfloat)
declare <4 x bfloat> @llvm.fabs.v4bf16(<4 x bfloat>)

define spir_kernel void @k(bfloat %x, <4 x bfloat> %v) {
  %a = call bfloat @llvm.fabs.bf16(bfloat %x)
  %b = tail call <4 x bfloat> @llvm.fabs.v4bf16(<4 x bfloat> %v)
  ret void
}
"""
        out = rewrite_module(mod)
        self.assertIn("%a = and i16 %x, 32767", out)
        self.assertIn("%b = and <4 x i16> %v, <i16 32767, i16 32767, i16 32767, i16 32767>", out)
        for bad in ("@llvm.fabs", "bitcast", "zext", "shl", "select", "bfloat"):
            self.assertNotIn(bad, out)

    def test_llvm_copysign_bf16_scalar_and_vector_lower_to_three_bitwise_ops(self):
        mod = """target triple = "spir64-unknown-unknown"
target datalayout = "e-p:64:64-G1"

declare bfloat @llvm.copysign.bf16(bfloat, bfloat)
declare <2 x bfloat> @llvm.copysign.v2bf16(<2 x bfloat>, <2 x bfloat>)

define spir_kernel void @k(bfloat %a, bfloat %b, <2 x bfloat> %va, <2 x bfloat> %vb) {
  %r = call bfloat @llvm.copysign.bf16(bfloat %a, bfloat %b)
  %vr = tail call <2 x bfloat> @llvm.copysign.v2bf16(<2 x bfloat> %va, <2 x bfloat> %vb)
  ret void
}
"""
        out = rewrite_module(mod)
        self.assertIn("%cs1m = and i16 %a, 32767", out)
        self.assertIn("%cs1s = and i16 %b, 32768", out)
        self.assertIn("%r = or i16 %cs1m, %cs1s", out)
        self.assertIn("%cs2m = and <2 x i16> %va, <i16 32767, i16 32767>", out)
        self.assertIn("%cs2s = and <2 x i16> %vb, <i16 32768, i16 32768>", out)
        self.assertIn("%vr = or <2 x i16> %cs2m, %cs2s", out)
        for bad in ("@llvm.copysign", "bitcast", "zext", "shl", "select", "bfloat"):
            self.assertNotIn(bad, out)

    def test_promoted_fpext_sign_op_fptrunc_fuses_to_bitwise_without_narrow(self):
        mod = """target triple = "spir64-unknown-unknown"
target datalayout = "e-p:64:64-G1"

declare float @llvm.fabs.f32(float)
declare spir_func float @_Z4fabsf(float)
declare spir_func float @_Z8copysignff(float, float)

define spir_kernel void @k(bfloat %x, bfloat %y, <4 x bfloat> %vx) {
  %wx = fpext bfloat %x to float
  %wy = fpext bfloat %y to float
  %neg = fneg float %wx
  %rneg = fptrunc float %neg to bfloat
  %ab = call float @llvm.fabs.f32(float %wx)
  %rab = fptrunc float %ab to bfloat
  %ab2 = call spir_func float @_Z4fabsf(float noundef %wx) #0
  %rab2 = fptrunc float %ab2 to bfloat
  %cs = call spir_func float @_Z8copysignff(float noundef %wx, float noundef %wy)
  %rcs = fptrunc float %cs to bfloat
  %wvx = fpext <4 x bfloat> %vx to <4 x float>
  %vneg = fneg <4 x float> %wvx
  %rvneg = fptrunc <4 x float> %vneg to <4 x bfloat>
  ret void
}
"""
        out = rewrite_module(mod)
        self.assertIn("%rneg = xor i16 %x, 32768", out)
        self.assertIn("%rab = and i16 %x, 32767", out)
        self.assertIn("%rab2 = and i16 %x, 32767", out)
        self.assertIn("%rcs = or i16 %cs4m, %cs4s", out)
        self.assertIn("%rvneg = xor <4 x i16> %vx, <i16 32768, i16 32768, i16 32768, i16 32768>", out)
        # None of the five fptrunc results emitted the 10-instruction RNE+NaN narrow_value sequence.
        self.assertNotIn("select i1", out)
        self.assertNotIn("bfloat", out)

    def test_promoted_tracking_resets_between_functions(self):
        mod = """target triple = "spir64-unknown-unknown"
target datalayout = "e-p:64:64-G1"

define spir_func void @f1(bfloat %x) {
  %1 = fpext bfloat %x to float
  %2 = fneg float %1
  %3 = fptrunc float %2 to bfloat
  ret void
}

define spir_func void @f2(float %2) {
  %3 = fptrunc float %2 to bfloat
  ret void
}
"""
        out = rewrite_module(mod)
        f1_body = out[out.index("@f1"):out.index("@f2")]
        f2_body = out[out.index("@f2"):]
        self.assertIn("%3 = xor i16 %x, 32768", f1_body)
        self.assertNotIn("select i1", f1_body)
        # f2's %2 is a plain float parameter, NOT f1's negated fpext: must keep RNE narrow_value.
        self.assertIn("select i1", f2_body)
        self.assertNotIn("xor i16 %x", f2_body)

    def test_bitwise_sign_ops_match_ieee754_for_all_65536_bf16_patterns(self):
        for bits in range(0x10000):
            f = struct.unpack("<f", struct.pack("<I", bits << 16))[0]
            is_nan = (bits & 0x7FFF) > 0x7F80
            neg_bits = bits ^ 0x8000
            abs_bits = bits & 0x7FFF
            if is_nan:
                self.assertGreater(neg_bits & 0x7FFF, 0x7F80)
                self.assertGreater(abs_bits & 0x7FFF, 0x7F80)
            else:
                want_neg = struct.unpack("<I", struct.pack("<f", -f))[0] >> 16
                want_abs = struct.unpack("<I", struct.pack("<f", math.fabs(f)))[0] >> 16
                self.assertEqual(neg_bits, want_neg, hex(bits))
                self.assertEqual(abs_bits, want_abs, hex(bits))
        # Spot-check copysign across positive/negative zeros, subnormals, normals, infs, and NaNs.
        samples = (0x0000, 0x8000, 0x0001, 0x8001, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1)
        for a in samples:
            fa = struct.unpack("<f", struct.pack("<I", a << 16))[0]
            for b in samples:
                fb = struct.unpack("<f", struct.pack("<I", b << 16))[0]
                got = (a & 0x7FFF) | (b & 0x8000)
                if (a & 0x7FFF) > 0x7F80:
                    self.assertGreater(got & 0x7FFF, 0x7F80)
                    self.assertEqual(got & 0x8000, b & 0x8000)
                else:
                    want = struct.unpack("<I", struct.pack("<f", math.copysign(fa, fb)))[0] >> 16
                    self.assertEqual(got, want, (hex(a), hex(b)))

    def test_opt_verifies_rewritten_bitwise_sign_ops(self):
        opt = os.environ.get("OPT") or shutil.which("opt")
        if not opt or not shutil.which(opt):
            self.skipTest("opt not available")
        mod = """target triple = "spir64-unknown-unknown"
target datalayout = "e-p:64:64-G1"

declare bfloat @llvm.fabs.bf16(bfloat)
declare <4 x bfloat> @llvm.copysign.v4bf16(<4 x bfloat>, <4 x bfloat>)

define spir_kernel void @k(bfloat %x, <4 x bfloat> %va, <4 x bfloat> %vb, ptr addrspace(1) %out) {
  %1 = fneg bfloat %x
  %2 = call bfloat @llvm.fabs.bf16(bfloat %1)
  %3 = call <4 x bfloat> @llvm.copysign.v4bf16(<4 x bfloat> %va, <4 x bfloat> %vb)
  %4 = fpext bfloat %2 to float
  %5 = fneg float %4
  %6 = fptrunc float %5 to bfloat
  store bfloat %6, ptr addrspace(1) %out, align 2
  ret void
}
"""
        out = rewrite_module(mod)
        r = subprocess.run([opt, "-passes=verify", "-disable-output"], input=out, text=True, capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr)


class DirectCompareAndSelectFusion(unittest.TestCase):
    def test_same_operand_nan_and_ordered_fcmp_lower_to_two_i16_ops(self):
        out = rewrite(
            "  %u = fcmp uno bfloat %x, %x\n"
            "  %o = fcmp ord bfloat %x, %x\n"
            "  %ne = fcmp une <4 x bfloat> %v, %v\n"
            "  %eq = fcmp oeq <4 x bfloat> %v, %v\n"
        )
        self.assertIn("%u = icmp ugt i16 %fc1m, 32640", out)
        self.assertIn("%o = icmp ule i16 %fc2m, 32640", out)
        self.assertIn("%ne = icmp ugt <4 x i16> %fc3m, <i16 32640, i16 32640, i16 32640, i16 32640>", out)
        self.assertIn("%eq = icmp ule <4 x i16> %fc4m, <i16 32640, i16 32640, i16 32640, i16 32640>", out)
        for bad in ("fcmp", "zext", "shl", "bitcast", "bfloat"):
            self.assertNotIn(bad, out)

    def test_zero_and_exact_const_fcmp_lower_without_float_widen(self):
        out = rewrite(
            "  %gt0 = fcmp ogt bfloat %x, 0.000000e+00\n"
            "  %lt0 = fcmp olt bfloat %x, -0.000000e+00\n"
            "  %swp = fcmp olt bfloat 0.000000e+00, %x\n"
            "  %eq0 = fcmp oeq <4 x bfloat> %v, zeroinitializer\n"
            "  %pinf = fcmp oeq bfloat %x, +inf\n"
            "  %ninf = fcmp une bfloat %x, -inf\n"
            "  %one = fcmp oeq bfloat %x, 1.000000e+00\n"
        )
        self.assertIn("%fc1s = add i16 %x, 65535", out)
        self.assertIn("%gt0 = icmp ult i16 %fc1s, 32640", out)
        self.assertIn("%fc2s = add i16 %x, 32767", out)
        self.assertIn("%lt0 = icmp ult i16 %fc2s, 32640", out)
        # Swapped `0.0 < %x` lowers identically to `%x > 0.0`.
        self.assertIn("%fc3s = add i16 %x, 65535", out)
        self.assertIn("%swp = icmp ult i16 %fc3s, 32640", out)
        self.assertIn("%eq0 = icmp eq <4 x i16> %fc4m, <i16 0, i16 0, i16 0, i16 0>", out)
        self.assertIn("%pinf = icmp eq i16 %x, 32640", out)
        self.assertIn("%ninf = icmp ne i16 %x, 65408", out)
        self.assertIn("%one = icmp eq i16 %x, 16256", out)
        for bad in ("fcmp", "zext", "shl", "bitcast", "bfloat"):
            self.assertNotIn(bad, out)

    def test_promoted_relu_and_clamp_fuse_fcmp_and_select_without_narrow(self):
        mod = """target triple = "spir64-unknown-unknown"
target datalayout = "e-p:64:64-G1"

define spir_kernel void @k(bfloat %x, bfloat %lo, bfloat %hi, <4 x bfloat> %vx) {
  %wx = fpext bfloat %x to float
  %wlo = fpext bfloat %lo to float
  %whi = fpext bfloat %hi to float
  %pos = fcmp ogt float %wx, 0.000000e+00
  %relu_f = select i1 %pos, float %wx, float 0.000000e+00
  %relu = fptrunc float %relu_f to bfloat
  %c_lo = fcmp olt float %wx, %wlo
  %s1 = select i1 %c_lo, float %wlo, float %wx
  %c_hi = fcmp ogt float %wx, %whi
  %s2 = select i1 %c_hi, float %whi, float %s1
  %clamped = fptrunc float %s2 to bfloat
  %wvx = fpext <4 x bfloat> %vx to <4 x float>
  %vpos = fcmp ogt <4 x float> %wvx, zeroinitializer
  %vrelu_f = select <4 x i1> %vpos, <4 x float> %wvx, <4 x float> zeroinitializer
  %vrelu = fptrunc <4 x float> %vrelu_f to <4 x bfloat>
  ret void
}
"""
        out = rewrite_module(mod)
        # ReLU comparison lowered directly on i16 %x and select fused without narrow_value.
        self.assertIn("%pos = icmp ult i16 %fc1s, 32640", out)
        self.assertIn("%relu = select i1 %pos, i16 %x, i16 0", out)
        self.assertIn("%sel2 = select i1 %c_lo, i16 %lo, i16 %x", out)
        self.assertIn("%clamped = select i1 %c_hi, i16 %hi, i16 %sel2", out)
        self.assertIn("%vpos = icmp ult <4 x i16> %fc3s, <i16 32640, i16 32640, i16 32640, i16 32640>", out)
        self.assertIn("%vrelu = select <4 x i1> %vpos, <4 x i16> %vx, <4 x i16> zeroinitializer", out)
        # Zero RNE+NaN narrow_value sequences emitted (no lshr/32767/32704 narrowing).
        self.assertNotIn("lshr", out)
        self.assertNotIn("32704", out)
        self.assertNotIn("bfloat", out)

    def test_inexact_float_const_keeps_widen_and_narrow(self):
        mod = """target triple = "spir64-unknown-unknown"
target datalayout = "e-p:64:64-G1"

define spir_kernel void @k(bfloat %x, i1 %c) {
  %wx = fpext bfloat %x to float
  %eq = fcmp oeq float %wx, 0x3FB99999A0000000
  %sel = select i1 %c, float %wx, float 0x3FB99999A0000000
  %out = fptrunc float %sel to bfloat
  ret void
}
"""
        out = rewrite_module(mod)
        # 0.1f is not exact in bf16: fcmp and fptrunc must NOT fold to i16.
        self.assertIn("%eq = fcmp oeq float %wx, 0x3FB99999A0000000", out)
        self.assertIn("%noutu = bitcast float %sel to i32", out)

    def test_widen_inf_const_to_f64_hex_on_arithmetic(self):
        out = rewrite("  %s = fadd bfloat %x, -inf\n  %t = fadd bfloat %x, +inf\n")
        self.assertIn("0xFFF0000000000000", out)
        self.assertIn("0x7FF0000000000000", out)

    def test_all_65536_bf16_patterns_match_ieee754_for_classify_and_zero_fcmp(self):
        for bits in range(0x10000):
            f = struct.unpack("<f", struct.pack("<I", bits << 16))[0]
            mag = bits & 0x7FFF
            is_nan = math.isnan(f)
            is_inf = math.isinf(f)
            is_fin = math.isfinite(f)
            # include/metal_stdlib direct 16-bit classification formulas.
            self.assertEqual(mag > 0x7F80, is_nan, hex(bits))
            self.assertEqual(mag == 0x7F80, is_inf, hex(bits))
            self.assertEqual(mag < 0x7F80, is_fin, hex(bits))
            # All 14 IEEE-754 zero-comparison formulas in emit_i16_fcmp_const.
            self.assertEqual(mag == 0, (not is_nan) and (f == 0.0), ("oeq", hex(bits)))
            self.assertEqual(mag != 0, is_nan or (f != 0.0), ("une", hex(bits)))
            self.assertEqual(mag > 0x7F80, is_nan, ("uno", hex(bits)))
            self.assertEqual(mag <= 0x7F80, not is_nan, ("ord", hex(bits)))
            self.assertEqual(((bits + 0xFFFF) & 0xFFFF) < 0x7F80, (not is_nan) and (f > 0.0), ("ogt", hex(bits)))
            self.assertEqual(((bits + 0xFFFF) & 0xFFFF) >= 0x7F80, is_nan or (f <= 0.0), ("ule", hex(bits)))
            self.assertEqual(((bits + 0x7FFF) & 0xFFFF) < 0x7F80, (not is_nan) and (f < 0.0), ("olt", hex(bits)))
            self.assertEqual(((bits + 0x7FFF) & 0xFFFF) >= 0x7F80, is_nan or (f >= 0.0), ("uge", hex(bits)))
            self.assertEqual((bits <= 0x7F80) or (bits == 0x8000), (not is_nan) and (f >= 0.0), ("oge", hex(bits)))
            self.assertEqual((bits > 0x7F80) and (bits != 0x8000), is_nan or (f < 0.0), ("ult", hex(bits)))
            self.assertEqual(((bits ^ 0x8000) <= 0x7F80) or (bits == 0), (not is_nan) and (f <= 0.0), ("ole", hex(bits)))
            self.assertEqual(((bits ^ 0x8000) > 0x7F80) and (bits != 0), is_nan or (f > 0.0), ("ugt", hex(bits)))
            self.assertEqual(((mag + 0xFFFF) & 0xFFFF) < 0x7F80, (not is_nan) and (f != 0.0), ("one", hex(bits)))
            self.assertEqual(((mag + 0xFFFF) & 0xFFFF) >= 0x7F80, is_nan or (f == 0.0), ("ueq", hex(bits)))
            # Exact non-zero constant equality/inequality against +inf, -inf, 1.0, -2.5.
            for cbits in (0x7F80, 0xFF80, 0x3F80, 0xC020):
                cf = struct.unpack("<f", struct.pack("<I", cbits << 16))[0]
                self.assertEqual(bits == cbits, (not is_nan) and (f == cf), ("oeq_c", hex(bits), hex(cbits)))
                self.assertEqual(bits != cbits, is_nan or (f != cf), ("une_c", hex(bits), hex(cbits)))

    def test_opt_verifies_direct_fcmp_and_select_fusion(self):
        opt = os.environ.get("OPT") or shutil.which("opt")
        if not opt or not shutil.which(opt):
            self.skipTest("opt not available")
        mod = """target triple = "spir64-unknown-unknown"
target datalayout = "e-p:64:64-G1"

define spir_kernel void @k(bfloat %x, bfloat %lo, bfloat %hi, <4 x bfloat> %vx, ptr addrspace(1) %out) {
  %c_nan = fcmp uno bfloat %x, %x
  %c_zero = fcmp oeq bfloat %x, 0.000000e+00
  %c_ge = fcmp oge bfloat %x, 0.000000e+00
  %c_le = fcmp ole bfloat %x, -0.000000e+00
  %c_one = fcmp one bfloat %x, 0.000000e+00
  %c_inf = fcmp oeq bfloat %x, +inf
  %wx = fpext bfloat %x to float
  %wlo = fpext bfloat %lo to float
  %whi = fpext bfloat %hi to float
  %pos = fcmp ogt float %wx, 0.000000e+00
  %rf = select i1 %pos, float %wx, float 0.000000e+00
  %r = fptrunc float %rf to bfloat
  %cl = fcmp olt float %wx, %wlo
  %s1 = select i1 %cl, float %wlo, float %wx
  %ch = fcmp ogt float %wx, %whi
  %s2 = select i1 %ch, float %whi, float %s1
  %clamped = fptrunc float %s2 to bfloat
  %wvx = fpext <4 x bfloat> %vx to <4 x float>
  %vpos = fcmp ogt <4 x float> %wvx, zeroinitializer
  %vrf = select <4 x i1> %vpos, <4 x float> %wvx, <4 x float> zeroinitializer
  %vr = fptrunc <4 x float> %vrf to <4 x bfloat>
  %m1 = xor i1 %c_nan, %c_zero
  %m2 = xor i1 %c_ge, %c_le
  %m3 = xor i1 %c_one, %c_inf
  %m4 = xor i1 %m1, %m2
  %m5 = xor i1 %m4, %m3
  %pick = select i1 %m5, bfloat %r, bfloat %clamped
  store bfloat %pick, ptr addrspace(1) %out, align 2
  ret void
}
"""
        out = rewrite_module(mod)
        r = subprocess.run([opt, "-passes=verify", "-disable-output"], input=out, text=True, capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
