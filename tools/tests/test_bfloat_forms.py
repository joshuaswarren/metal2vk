#!/usr/bin/env python3
"""cases/bfloat_forms.metal: bfloat as TensorFold's Qwen4 and Inkling kernels write it. A `0.0bf` literal, a `bfloat4`
filled from one scalar, a conditional between a `bfloat4` in device memory and one in thread memory, `frag<bfloat>(lo, hi)`
for an alias template of `vec<T, 8>`, bfloat bits read through `packed_ushort4` at any element, and `frexp` and `modf`
with a reference for the second result. Checked four ways:

  Literals      the driver's bfloat_literals: every bfloat from its own value, the ties, the ends of the range, and
                which spellings are a literal. No compiler.
  Constructors  the driver's vec_ctor_calls and vec_declarations on an alias template: which spellings are routed
                through the shim's m2v::mk and which are types that stay. No compiler.
  Shim          the kernel through the driver's source passes, compiled for this machine and run one thread per row.
                Every word it writes must equal the reference: the test values are whole numbers and powers of two, so
                the reference is exact however the compiler contracts a multiply and an add. Without the passes the
                kernel does not compile, which is the negative control. Needs CLANG and a C++ compiler.
  FrontDoor     the sweep driver and tools/m2v-compile on the case, and a module spirv-val accepts. Needs CLANG, OPT,
                CLSPV and SPIRV_VAL.

The conditional's pass reads clang's diagnostics; tools/tests/test_constant_struct_copy.py checks it on diagnostics
written there. None of this is a GPU run. A missing tool skips its layer, or fails it when M2V_REQUIRE_E2E is set.
"""
import fractions
import json
import math
import os
import pathlib
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CASE = ROOT / "cases" / "bfloat_forms.metal"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "sweep"))
import constant_copy
import m2v_sweep
import test_coopmat_epilogue as harness

INFINITY = 0x7F80


def bfloat_value(bits):
    """The number a bfloat's 16 bits hold: a bfloat is the upper half of a float."""
    return fractions.Fraction(struct.unpack("<f", struct.pack("<I", bits << 16))[0])


def through_float(text):
    """The bits a decimal gets when it is rounded to float first and to bfloat after: what the pass must not do."""
    u = struct.unpack("<I", struct.pack("<f", float(text)))[0]
    return (u + 0x7FFF + ((u >> 16) & 1)) >> 16


def literal(text):
    """The bits the pass gives one literal."""
    out = m2v_sweep.bfloat_literals(text)
    m = re.fullmatch(r"metal::numeric_limits<metal::bfloat>::from_bits\(0x([0-9A-F]{4})\)", out)
    assert m, out
    return int(m.group(1), 16)


class Literals(unittest.TestCase):
    def test_every_bfloat_is_the_nearest_to_itself(self):
        for bits in range(INFINITY):
            if m2v_sweep.bfloat_bits(bfloat_value(bits)) != bits:
                self.fail(f"0x{bits:04X}")

    def test_a_tie_goes_to_the_even_neighbour_and_anything_else_to_the_nearer(self):
        r = random.Random(7)
        nudge = fractions.Fraction(1, 10 ** 60)
        for lo in [0, 1, 0x7E, 0x7F, 0x80, 0x3F7F, 0x3F80, 0x3F81, 0x7F7D, 0x7F7E] + [r.randrange(INFINITY - 1) for _ in range(3000)]:
            a, b = bfloat_value(lo), bfloat_value(lo + 1)
            mid = (a + b) / 2
            self.assertEqual(m2v_sweep.bfloat_bits(mid), lo + (lo & 1), hex(lo))
            self.assertEqual(m2v_sweep.bfloat_bits(mid - nudge), lo, hex(lo))
            self.assertEqual(m2v_sweep.bfloat_bits(mid + nudge), lo + 1, hex(lo))

    def test_the_ends_of_the_range(self):
        largest, below = bfloat_value(0x7F7F), bfloat_value(0x7F7E)
        step = largest - below
        self.assertEqual(m2v_sweep.bfloat_bits(largest + step / 2), INFINITY)       # the tie with the next power of two, which is even
        self.assertEqual(m2v_sweep.bfloat_bits(largest + step / 2 - fractions.Fraction(1, 10 ** 9)), 0x7F7F)
        self.assertEqual(m2v_sweep.bfloat_bits(fractions.Fraction(10) ** 60), INFINITY)
        smallest = bfloat_value(1)
        self.assertEqual(m2v_sweep.bfloat_bits(fractions.Fraction(0)), 0)
        self.assertEqual(m2v_sweep.bfloat_bits(smallest / 2), 0)                     # a tie with zero
        self.assertEqual(m2v_sweep.bfloat_bits(smallest / 2 + fractions.Fraction(1, 10 ** 90)), 1)
        self.assertEqual(m2v_sweep.bfloat_bits(fractions.Fraction(1, 10 ** 90)), 0)

    def test_the_spellings_of_a_literal(self):
        for text, bits in (("0.0bf", 0x0000), ("1.0bf", 0x3F80), ("1.5bf", 0x3FC0), (".25bf", 0x3E80), ("2.bf", 0x4000), ("2e2bf", 0x4348),
                           ("2.5e-1bf", 0x3E80), ("1.E+1bf", 0x4120), ("0.1bf", 0x3DCD), ("1e39bf", INFINITY), ("1e-46bf", 0x0000)):
            with self.subTest(text):
                self.assertEqual(literal(text), bits)

    def test_a_literal_is_rounded_once(self):
        # 1.0039063 is above the tie between 1.0 and 1.0078125; the float nearest to it is the tie itself, which rounds down to the even 1.0
        self.assertEqual(literal("1.0039063bf"), 0x3F81)
        self.assertEqual(through_float("1.0039063"), 0x3F80)
        self.assertEqual(literal("1.00390625bf"), 0x3F80)                            # the tie, written out
        for text in ("0.1", "1.5", "3.14159", "65504.0", "1e-40"):
            self.assertEqual(literal(text + "bf"), through_float(text), text)       # away from a tie the two agree

    def test_text_that_is_not_a_literal_stays(self):
        for text in ('log("0.0bf")', "x.0bf", "a1.5bf", "10bf", "0.0f", "1.5bfx", "1.5bf2", "1.5bf.x", "0x1.8p0bf", "1.5 bf", "sbf", "1.5BF"):
            with self.subTest(text):
                self.assertEqual(m2v_sweep.bfloat_literals(text), text)

    def test_a_literal_inside_an_expression(self):
        self.assertEqual(m2v_sweep.bfloat_literals('f(0.0bf, "1.0bf", -1.5bf)+2.0bf;'),
                         'f(metal::numeric_limits<metal::bfloat>::from_bits(0x0000), "1.0bf", -metal::numeric_limits<metal::bfloat>::from_bits(0x3FC0))'
                         "+metal::numeric_limits<metal::bfloat>::from_bits(0x4000);")
        # the float pass that follows leaves the bits alone
        once = m2v_sweep.bfloat_literals("bfloat4(0.0bf)")
        self.assertEqual(m2v_sweep.float_literals(once), once)


ALIAS = """namespace tfp {
template <typename T>
using frag = vec<T, 8>;
inline void get(thread frag<bfloat>& f, bfloat4 lo, bfloat4 hi) {
  f = frag<bfloat>(lo, hi);
}
}
"""


def routed(body):
    """`body` after the two passes, in the driver's order, in a text that declares the alias template."""
    out = m2v_sweep.vec_ctor_calls(m2v_sweep.vec_declarations(ALIAS + body))
    return out[out.index("}\n}\n") + 4:]


class Constructors(unittest.TestCase):
    def test_a_functional_cast_goes_through_mk(self):
        out = m2v_sweep.vec_ctor_calls(ALIAS)
        self.assertEqual(out, ALIAS.replace("f = frag<bfloat>(lo, hi);", "f = m2v::mk<frag<bfloat> >(lo, hi);"))

    def test_the_namespace_stays_with_the_name(self):
        self.assertEqual(routed("x = tfp::frag<bfloat>(v0, v1);\n"), "x = m2v::mk<tfp::frag<bfloat> >(v0, v1);\n")
        self.assertEqual(routed("x = a::b :: frag <T> (v, w);\n"), "x = m2v::mk<a::b :: frag <T> >(v, w);\n")
        self.assertEqual(routed("fa = tfp::frag<bfloat>(v0, bfloat4(bfloat(0.0f)));\n"), "fa = m2v::mk<tfp::frag<bfloat> >(v0, bfloat4(bfloat(0.0f)));\n")

    def test_a_cast_of_one_argument_stays(self):
        # clang takes these as they are, and the kernels that compile today are full of them: their text must not change
        for text in ("t[i] = tfp::frag<float>(0.0f);\n", "acc[i][0] = frag<float>(0);\n", "c = (frag<float>(0.0f) + c) + d;\n",
                     "  frag<float> s[2] = {frag<float>(0), frag<float>(0)};\n", "x = frag<float>(f(a, b));\n", "x = frag<float>();\n",
                     "  frag<float> s(0.0f);\n", "  const tfp::frag<float> s(f(a, b));\n"):
            with self.subTest(text):
                self.assertEqual(routed(text), text)

    def test_arguments_are_counted_outside_brackets(self):
        for args, count in (("", 0), (" ", 0), ("a", 1), ("a, b", 2), ("f(a, b)", 1), ("f(a, b), c", 2), ("t[i, j]", 1), ("S{1, 2}, 3", 2),
                            # a comparison is not a bracket, so neither is a template argument list
                            ("(r0 < rows) ? a : b, (r1 < rows) ? c : d", 2), ("a < b ? x : y, z", 2), ("g<int, 2>()", 2)):
            with self.subTest(args):
                self.assertEqual(m2v_sweep.argument_count(args), count)

    def test_arguments_that_compare_are_two_arguments(self):
        # the shape of TensorFold's fp8 kernels: each half is a conditional
        text = "fa = tfp::frag<bfloat>(\n    (r0 < rows) ? *p0 : zero,\n    (r1 < rows) ? *p1 : zero);\n"
        self.assertEqual(routed(text), text.replace("tfp::frag<bfloat>(", "m2v::mk<tfp::frag<bfloat> >("))

    def test_a_cast_over_two_lines(self):
        self.assertEqual(routed("fa = tfp::frag<bfloat>(\n    lo, hi);\n"), "fa = m2v::mk<tfp::frag<bfloat> >(\n    lo, hi);\n")

    def test_template_arguments_are_read_to_their_end(self):
        self.assertEqual(routed("x = frag<typename S<int, 2>::type>(a, b);\n"), "x = m2v::mk<frag<typename S<int, 2>::type> >(a, b);\n")

    def test_a_declaration_with_arguments_becomes_an_initializer(self):
        self.assertEqual(routed("  const tfp::frag<bfloat> b0(unpack(t0[k]), unpack(t1[k]));\n"),
                         "  const tfp::frag<bfloat> b0 = m2v::mk<tfp::frag<bfloat> >(unpack(t0[k]), unpack(t1[k]));\n")
        self.assertEqual(routed("  frag<float> s(lo, hi);\n"), "  frag<float> s = m2v::mk<frag<float> >(lo, hi);\n")

    def test_a_type_stays(self):
        for text in ("inline void put(thread const tfp::frag<float>& f, device float* p);\n",     # a parameter
                     "  tfp::frag<bfloat> b0, b1, fa;\n",                                         # declarations without arguments
                     "  tfp::frag<float> slo(0.0f), shi(0.0f);\n",                                # two declarators: clang takes one scalar each
                     "tfp::frag<float> make(float x);\n",                                         # a function
                     "  frag<float> pick(Row r);\n",
                     "struct W { operator frag<float>() const; };\n",                             # a conversion operator
                     "  thread tfp::frag<float>* tot_lo;\n",
                     "  tfp::frag<float> tot[1];\n",
                     # a reference and a pointer to an array: the parenthesis belongs to the name (TensorFold's k_loop helpers)
                     "inline void k_loop(thread frag<float> (&acc)[TM][2], const device bfloat* x);\n",
                     "inline void k_loop(thread frag<float>(&acc)[2], int k);\n",
                     "inline void rows(thread tfp::frag<float> (*acc)[2], int k);\n",
                     "  frag<float> (*make)(float, float) = nullptr;\n"):
            with self.subTest(text):
                self.assertEqual(routed(text), text)

    def test_an_argument_that_starts_with_a_star_is_an_argument(self):
        self.assertEqual(routed("f = frag<bfloat>(*(const threadgroup bfloat4*)q, *(const threadgroup bfloat4*)(q + 8 * ld));\n"),
                         "f = m2v::mk<frag<bfloat> >(*(const threadgroup bfloat4*)q, *(const threadgroup bfloat4*)(q + 8 * ld));\n")
        self.assertEqual(routed("f = frag<float>(*lo, *hi);\n"), "f = m2v::mk<frag<float> >(*lo, *hi);\n")
        self.assertEqual(routed("f = frag<float>(*lo, *hi)[0] + g;\n"), "f = m2v::mk<frag<float> >(*lo, *hi)[0] + g;\n")

    def test_another_name_is_not_the_alias(self):
        for text in ("x = refrag<bfloat>(a, b);\n", "x = frag2<bfloat>(a, b);\n", "x = other<frag<bfloat> >(a, b);\n"):
            with self.subTest(text):
                self.assertEqual(routed(text), text)
        # comparisons that happen to start like template arguments, the second with a call after its `>`
        for text in ("ok = frag < n && (a > b);", "ok = frag < n && (a > (b, c));", "ok = frag < n; t = a > (b, c);", "ok = frag < f(a) > (b, c);"):
            with self.subTest(text):
                self.assertEqual(m2v_sweep.alias_template_ctor_calls(text, "frag"), text)

    def test_the_passes_can_run_again(self):
        once = routed("x = tfp::frag<bfloat>(v0, v1);\n  const tfp::frag<bfloat> b0(lo, hi);\n")
        self.assertEqual(m2v_sweep.vec_ctor_calls(m2v_sweep.vec_declarations(once)), once)

    def test_a_text_without_the_alias_is_untouched(self):
        text = "x = frag<bfloat>(a, b);\nconst frag<bfloat> y(a, b);\n"
        self.assertEqual(m2v_sweep.vec_ctor_calls(m2v_sweep.vec_declarations(text)), text)


# The kernel once per row, and what the compiled kernel needs of this machine: OpenCL's frexp and modf under the names clang gives them, and
# the compiler's own float-to-bfloat narrowing, which x86 calls to move a bfloat and a libgcc before 13 does not have.
DRIVER = r"""
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
typedef unsigned uint;
struct BfArgs { uint rows, cols; };
static uint builtin_calls;
extern "C" float m2v_host_frexp(float x, int* e) __asm__("_Z5frexpfPU9CLgenerici");
extern "C" float m2v_host_frexp(float x, int* e) { builtin_calls++; return std::frexp(x, e); }
extern "C" float m2v_host_modf(float x, float* i) __asm__("_Z4modffPU9CLgenericf");
extern "C" float m2v_host_modf(float x, float* i) { builtin_calls += 0x10000u; return std::modf(x, i); }
extern "C" _Float16 __truncsfbf2(float f) {   // round to nearest even; the 16 bits go back in the register a bfloat is returned in
  uint u; std::memcpy(&u, &f, 4);
  unsigned short b = (u & 0x7FFFFFFFu) > 0x7F800000u ? (unsigned short)((u >> 16) | 0x0040u) : (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
  _Float16 r; std::memcpy(&r, &b, 2); return r;
}
extern "C" void bfloat_forms(const unsigned short* x, const unsigned short* w, float* out, const BfArgs& a, uint row);
EXTRA_DECLS

int main(int argc, char** argv) {
  if (argc < 5) return 2;
  const uint threads = std::atoi(argv[1]);
  const BfArgs a = {(uint)std::atoi(argv[2]), (uint)std::atoi(argv[3])};
  std::vector<unsigned short> x(a.rows * a.cols + 1), w(a.cols + 3);
  if (std::fread(x.data(), 2, a.rows * a.cols, stdin) != a.rows * a.cols || std::fread(w.data(), 2, w.size(), stdin) != w.size()) return 3;
  std::vector<float> out(threads * 8, -1.0f);
  for (uint row = 0; row < threads; row++) bfloat_forms(x.data(), w.data(), out.data(), a, row);
  std::fwrite(out.data(), 4, out.size(), stdout);
  std::fwrite(&builtin_calls, 4, 1, stdout);
  EXTRA_CALLS
  return 0;
}
"""

# Kernels beside the case: every way to fill a bfloat vector from one scalar, frexp and modf in both spellings, and the layout of the two
# packed vectors.
EXTRA = r"""
struct Packed { uchar tag; packed_ushort4 bits; uchar tail; packed_uint2 words; };
static_assert(sizeof(Packed) == 20 && alignof(Packed) == 4, "a packed vector is aligned to its element");
static_assert(__builtin_offsetof(Packed, bits) == 2 && __builtin_offsetof(Packed, words) == 12, "a packed vector is aligned to its element");
static_assert(sizeof(packed_ushort4) == sizeof(ushort4) && sizeof(packed_uint2) == sizeof(uint2), "a packed vector has the vector's size");

kernel void fills(device const float* in, device float* out) {
  const float f = in[0];
  const bfloat4 from_bfloat = bfloat4(bfloat(f));
  const bfloat4 from_float = bfloat4(f);
  const bfloat4 from_half = bfloat4(half(f));
  const bfloat4 from_int = bfloat4(int(f));
  const bfloat3 three = bfloat3(bfloat(f));
  const bfloat2 two = bfloat2(1.5bf);
  const bfloat4 from_vector = bfloat4(float4(f, f + 1.0f, f + 2.0f, f + 3.0f));
  const bfloat4 listed = bfloat4(bfloat(f), bfloat(2.0f), bfloat(3.0f), bfloat(4.0f));
  for (int i = 0; i < 4; i++) {
    out[i] = float(from_bfloat[i]);
    out[4 + i] = float(from_float[i]);
    out[8 + i] = float(from_half[i]);
    out[12 + i] = float(from_int[i]);
    out[16 + i] = float(from_vector[i]);
    out[20 + i] = float(listed[i]);
  }
  for (int i = 0; i < 3; i++) out[24 + i] = float(three[i]);
  for (int i = 0; i < 2; i++) out[27 + i] = float(two[i]);
  // eight from a bfloat4 and four scalars; and a float vector from two bfloat4s
  const vec<bfloat, 8> mixed = bff::frag<bfloat>(listed, bfloat(5.0f), 6.0f, bfloat(7.0f), 8.0f);
  const bff::frag<float> widened = bff::frag<float>(listed, from_vector);
  for (int i = 0; i < 8; i++) {
    out[32 + i] = float(mixed[i]);
    out[40 + i] = widened[i];
  }
  const packed_ushort4 made = packed_ushort4(as_type<ushort4>(float2(f, 2.0f)));
  const packed_uint2 pair = packed_uint2(7u, 9u);
  const packed_ushort4 four = packed_ushort4(ushort(1), ushort(2), ushort(3), ushort(4));
  out[48] = float(made.y) + float(made.w) * 4.0f;
  out[49] = float(pair.x * 16u + pair.y) + float(four.x + four.y * 2 + four.z * 4 + four.w * 8) * 1000.0f;
}

kernel void parts(device const float* in, device float* out, device int* exponents) {
  int by_reference = 0, by_pointer = 0;
  out[0] = frexp(in[0], by_reference);          // Metal's
  out[1] = frexp(in[0], &by_pointer);           // OpenCL's, which a kernel taken from OpenCL may write
  out[2] = metal::frexp(in[0], exponents[0]);   // a result in device memory
  exponents[1] = by_reference;
  exponents[2] = by_pointer;
  float whole_by_reference = 0.0f, whole_by_pointer = 0.0f;
  out[3] = modf(in[0], whole_by_reference);
  out[4] = modf(in[0], &whole_by_pointer);
  out[5] = whole_by_reference;
  out[6] = whole_by_pointer;
  const float2 both = float2(in[0], in[0] * 2.0f);
  int2 exps = int2(0, 0);
  const float2 mant = frexp(both, exps);        // a vector takes the same reference
  out[7] = mant.x + mant.y;
  exponents[3] = exps.x + exps.y * 256;
}
"""
EXTRA_DECLS = """extern "C" void fills(const float* in, float* out);
extern "C" void parts(const float* in, float* out, int* exponents);
"""

HOST_FLAGS = ["--target=x86_64-unknown-linux-gnu", "-x", "cl", "-cl-std=clc++2021", "-Xclang", "-finclude-default-header",
              "-cl-ext=-__opencl_c_generic_address_space", "-O1", "-fPIC", "-w", f"-I{ROOT / 'include'}"]
WEIGHTS = (-4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0)


def bits_of(values):
    """Values that a bfloat holds exactly, as bfloat bits."""
    out = []
    for v in values:
        u = struct.unpack("<I", struct.pack("<f", v))[0]
        assert u & 0xFFFF == 0, v
        out.append(u >> 16)
    return out


def inputs(rows, cols, seed):
    r = random.Random(seed)
    x = [float(r.randint(-8, 8)) for _ in range(rows * cols)]
    w = [r.choice(WEIGHTS) for _ in range(cols + 3)]
    return x, w


def reference(threads, rows, cols, x, w):
    """The eight floats of every thread. Every product and every sum is a multiple of 0.5 below 2^24, so float arithmetic is exact."""
    out = []
    for row in range(threads):
        live = row < rows
        shift = row & 3
        dot = sum((x[row * cols + k] * w[shift + k] for k in range(cols)), 0.0) if live else 0.0
        last = x[row * cols + cols - 1] if live and cols else 0.0
        mantissa, exponent = math.frexp(dot)
        part, whole = math.modf(dot * 0.25)
        out += [dot, mantissa, float(exponent), last, whole, part, 129.0, 201.75]
    return struct.pack(f"<{len(out)}f", *out)


def host_compiler(clang, cl, obj=None):
    """run(flags) for constant_copy.compile(): the text for this machine."""
    def run(flags):
        tail = ["-c", str(cl), "-o", str(obj)] if obj else ["-fsyntax-only", str(cl)]
        r = subprocess.run([clang, *HOST_FLAGS, *flags, *tail], capture_output=True, text=True, timeout=300, check=False)
        return r.returncode, r.stdout + r.stderr
    return run


class Shim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        td = pathlib.Path(cls.dir.name)
        cls.clang, cxx = harness.tool("CLANG", "clang"), harness.tool("CXX", "c++")
        (td / "probe.cl").write_text("#include <metal_stdlib>\n")
        if host_compiler(cls.clang, td / "probe.cl")(())[0] and not os.environ.get("M2V_REQUIRE_E2E"):
            raise unittest.SkipTest(f"{cls.clang} cannot parse the shim")
        cls.cl = td / "k.cl"
        cls.cl.write_text(m2v_sweep.rewrite_source(CASE.read_text() + EXTRA))
        rc, out, cls.wrapped = constant_copy.compile(cls.cl, host_compiler(cls.clang, cls.cl, td / "k.o"))
        if rc:
            raise AssertionError(f"the case does not compile:\n{out[-3000:]}")
        (td / "driver.cpp").write_text(DRIVER.replace("EXTRA_DECLS", EXTRA_DECLS).replace("EXTRA_CALLS", """
  float in[1] = {(float)std::atof(argv[4])}, filled[50], parted[8];
  int exponents[4] = {0, 0, 0, 0};
  fills(in, filled);
  builtin_calls = 0;
  parts(in, parted, exponents);
  std::fwrite(filled, 4, 50, stdout);
  std::fwrite(parted, 4, 8, stdout);
  std::fwrite(exponents, 4, 4, stdout);
  std::fwrite(&builtin_calls, 4, 1, stdout);"""))
        # frexp of a vector, for the kernel `parts`: element by element
        (td / "vector.cpp").write_text(r"""
#include <cmath>
typedef float float2 __attribute__((vector_size(8)));
typedef int int2 __attribute__((vector_size(8)));
extern "C" float2 m2v_host_frexp2(float2 x, int2* e) __asm__("_Z5frexpDv2_fPU9CLgenericDv2_i");
extern "C" float2 m2v_host_frexp2(float2 x, int2* e) { float2 m; for (int i = 0; i < 2; i++) { int ei; m[i] = std::frexp(x[i], &ei); (*e)[i] = ei; } return m; }
""")
        r = subprocess.run([cxx, "-O1", "-w", str(td / "driver.cpp"), str(td / "vector.cpp"), str(td / "k.o"), "-o", str(td / "run")],
                           capture_output=True, text=True, timeout=300, check=False)
        if r.returncode:
            raise AssertionError(f"the driver does not link:\n{r.stderr[-3000:]}")
        cls.exe = td / "run"

    def run_case(self, threads, rows, cols, seed, scalar=1.0):
        x, w = inputs(rows, cols, seed)
        data = struct.pack(f"<{len(x)}H", *bits_of(x)) + struct.pack(f"<{len(w)}H", *bits_of(w))
        r = subprocess.run([str(self.exe), str(threads), str(rows), str(cols), repr(scalar)], input=data, capture_output=True, timeout=120, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        words = threads * 8 * 4
        self.calls = struct.unpack("<I", r.stdout[words:words + 4])[0]
        tail = r.stdout[words + 4:]
        self.filled = struct.unpack("<50f", tail[:200])
        self.parted = struct.unpack("<8f", tail[200:232])
        self.exponents = struct.unpack("<4i", tail[232:248])
        self.part_calls = struct.unpack("<I", tail[248:252])[0]
        return r.stdout[:words], reference(threads, rows, cols, x, w), (x, w)

    def test_every_word_is_the_reference(self):
        for threads, rows, cols, seed in ((1, 1, 8, 1), (4, 4, 8, 2), (9, 7, 16, 3), (40, 33, 64, 4), (12, 0, 8, 5), (6, 6, 0, 6)):
            with self.subTest(threads=threads, rows=rows, cols=cols, seed=seed):
                got, want, _ = self.run_case(threads, rows, cols, seed)
                self.assertEqual(got, want)
                # one frexp and one modf a thread, both OpenCL's builtin under the shim's reference overloads
                self.assertEqual(self.calls, threads * 0x10001)

    def test_the_inputs_reach_every_branch_of_the_reference(self):
        # rows past the data, every start in w, sums of both signs and zero, a fraction of each sign: otherwise a wrong read could agree
        got, _, (x, w) = self.run_case(40, 33, 64, 4)
        words = struct.unpack(f"<{40 * 8}f", got)
        dots = words[0::8]
        self.assertTrue(any(d > 0 for d in dots) and any(d < 0 for d in dots))
        self.assertEqual(set(dots[33:]), {0.0})
        self.assertTrue(any(p > 0 for p in words[5::8]) and any(p < 0 for p in words[5::8]))
        self.assertGreater(len(set(words[2::8])), 3)
        self.assertEqual(set(w), set(WEIGHTS))
        # a row read one element off in w gives another sum, so the packed read's start is seen
        for row in range(4):
            shifted = sum(x[row * 64 + k] * w[((row + 1) & 3) + k] for k in range(64))
            self.assertNotEqual(shifted, dots[row])

    def test_a_row_past_the_data_reads_nothing(self):
        # the conditional must not read its other operand: with no rows there is one element of x, and the driver gives it no data
        got, want, _ = self.run_case(5, 0, 64, 9)
        self.assertEqual(got, want)
        self.assertEqual(struct.unpack("<40f", got)[0::8], (0.0,) * 5)

    def test_one_scalar_fills_a_bfloat_vector(self):
        for scalar in (3.0, -0.5, 96.0):
            with self.subTest(scalar=scalar):
                self.run_case(1, 1, 8, 1, scalar)
                f = self.filled
                self.assertEqual(f[0:4], (scalar,) * 4)                    # from a bfloat
                self.assertEqual(f[4:8], (scalar,) * 4)                    # from a float
                self.assertEqual(f[8:12], (scalar,) * 4)                   # from a half
                self.assertEqual(f[12:16], (float(int(scalar)),) * 4)      # from an int
                self.assertEqual(f[16:20], (scalar, scalar + 1, scalar + 2, scalar + 3))   # a vector still converts element by element
                self.assertEqual(f[20:24], (scalar, 2.0, 3.0, 4.0))        # and four scalars are four elements
                self.assertEqual(f[24:27], (scalar,) * 3)
                self.assertEqual(f[27:29], (1.5,) * 2)

    def test_a_longer_vector_takes_bfloat_vectors_and_scalars(self):
        self.run_case(1, 1, 8, 1, 3.0)
        self.assertEqual(self.filled[32:40], (3.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0))
        self.assertEqual(self.filled[40:48], (3.0, 2.0, 3.0, 4.0, 3.0, 4.0, 5.0, 6.0))

    def test_a_packed_vector_is_built_like_its_vector(self):
        self.run_case(1, 1, 8, 1, 3.0)
        # the upper halves of the floats 3.0 and 2.0; then 7 * 16 + 9, and 1 + 2 * 2 + 3 * 4 + 4 * 8 a thousand times
        self.assertEqual(self.filled[48], float(0x4040 + 0x4000 * 4))
        self.assertEqual(self.filled[49], 121.0 + 49000.0)

    def test_frexp_and_modf_take_a_reference_or_a_pointer(self):
        for scalar in (10.5, -0.375, 0.0, 1024.0):
            with self.subTest(scalar=scalar):
                self.run_case(1, 1, 8, 1, scalar)
                mantissa, exponent = math.frexp(scalar)
                part, whole = math.modf(scalar)
                self.assertEqual(self.parted[0:3], (mantissa,) * 3)
                self.assertEqual(self.exponents[0:3], (exponent,) * 3)
                self.assertEqual(self.parted[3:7], (part, part, whole, whole))
                m2, e2 = math.frexp(scalar * 2.0)
                self.assertEqual(self.parted[7], mantissa + m2)
                self.assertEqual(self.exponents[3], exponent + e2 * 256)
                # three scalar frexp calls and two modf calls reached OpenCL's builtins; the vector one has a function of its own
                self.assertEqual(self.part_calls, 0x20003)

    def syntax(self, text, passes=True):
        """Exit status and errors of clang on a kernel source, through the passes or as it is written."""
        cl = pathlib.Path(self.dir.name) / "syntax.cl"
        text = "#include <metal_stdlib>\nusing namespace metal;\n" + text
        cl.write_text(m2v_sweep.rewrite_source(text) if passes else text)
        run = host_compiler(self.clang, cl)
        rc, out = constant_copy.compile(cl, run)[:2] if passes else run(())
        return rc, [ln.split(" error: ")[1] for ln in out.splitlines() if " error: " in ln]

    def test_without_the_passes_the_case_does_not_compile(self):
        # the negative control: each form is an error of its own, so a clang that takes one of them leaves that pass nothing to do
        rc, errors = self.syntax(CASE.read_text().split("using namespace metal;")[1], passes=False)
        self.assertNotEqual(rc, 0)
        for message in ("invalid suffix 'bf' on floating constant", "excess elements in scalar initializer",
                        "incompatible operand types ('const __global bfloat4' and"):
            self.assertTrue(any(message in e for e in errors), (message, errors))

    def test_the_conditionals_of_the_case_are_wrapped(self):
        text = self.cl.read_text()
        head = text[:text.index("kernel void bfloat_forms")]
        self.assertEqual(sorted(re.findall(r"m2v_constant_value\(((?:[^()]|\([^()]*\))+)\)", head)),
                         ["*(const device bfloat4*)(x + row * a.cols + k)", "*reinterpret_cast<const device bfloat4*>(x + row * a.cols + k + 4u)", "zero"])
        self.assertEqual(self.wrapped, 3)
        # the value `bfloat4(bfloat(0.0f))` is not an object and is not wrapped
        self.assertIn(": bfloat4(bfloat(0.0f));", head)

    def test_a_conditional_between_other_operands_is_left(self):
        cases = {
            # two classes
            "struct A { int v; }; struct B { int v; };\nkernel void k(device A* a, device int* out) { B b = {1}; out[0] = (out[1] ? a[0] : b).v; }\n":
                "incompatible operand types ('__global A' and '__private B')",
            # a conditional that a macro writes: clang gives the macro's call as both operands
            "#define PICK(c, a, b) ((c) ? (a) : (b))\nstruct A { int v; };\n"
            "kernel void k(device A* a, device int* out) { A t = {1}; out[0] = PICK(out[1], a[0], t).v; }\n":
                "incompatible operand types ('__global A' and '__private A')",
        }
        for text, error in cases.items():
            with self.subTest(error):
                rc, errors = self.syntax(text)
                self.assertNotEqual(rc, 0)
                self.assertEqual(errors, [error])
                self.assertNotIn("m2v_constant_value", (pathlib.Path(self.dir.name) / "syntax.cl").read_text())

    def test_a_conditional_between_two_objects_of_one_class_compiles(self):
        # device against constant, device against threadgroup, an alias of the class, and a conditional inside a conditional
        rc, errors = self.syntax("""struct Mark { int a; float b; };
typedef Mark Tag;
constant Mark FIXED[2] = {{1, 2.0f}, {3, 4.0f}};
kernel void k(device const Mark* marks, device const Tag* tags, device float* out, threadgroup Mark* shared, uint n) {
  const Mark local = {5, 6.0f};
  const Mark a = n > 1u ? marks[0] : FIXED[1];
  const Mark b = n > 2u ? marks[1] : shared[0];
  const Tag c = n > 3u ? tags[0] : local;
  const Mark d = n > 4u ? (n > 5u ? marks[2] : local) : FIXED[0];
  out[0] = a.b + b.b + c.b + d.b;
}
""")
        self.assertEqual((rc, errors), (0, []))
        text = (pathlib.Path(self.dir.name) / "syntax.cl").read_text()
        self.assertEqual(text.count("m2v_constant_value("), 9)


# The driver's own entry point in a process of its own: it reads the tools from the environment when it is imported.
PROBE = r"""
import json, pathlib, sys
sys.path.insert(0, sys.argv[1])
import m2v_sweep
row, paths = m2v_sweep.compile_entry(pathlib.Path(sys.argv[2]), "bfloat_forms", outdir=pathlib.Path(sys.argv[3]), setname="cases")
cl, ll = paths.get("cl"), paths.get("ll")
print(json.dumps({"row": {k: row.get(k) for k in ("parse", "ir", "spv", "val", "error")}, "cl": pathlib.Path(cl).read_text() if cl else "",
                  "ll": pathlib.Path(ll).read_text() if ll and pathlib.Path(ll).exists() else ""}))
"""


class FrontDoor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tools = {env: harness.tool(env, name) for env, name in (("CLANG", "clang"), ("OPT", "opt"), ("CLSPV", "clspv"),
                                                                 ("SPIRV_VAL", "spirv-val"))}
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.tools = tools
        cls.env = dict(os.environ, **tools, PATH=os.pathsep.join([str(pathlib.Path(tools["SPIRV_VAL"]).parent), os.environ["PATH"]]))

    def test_m2v_compile_gives_a_module_spirv_val_accepts(self):
        td = pathlib.Path(self.dir.name) / "cli"
        r = subprocess.run([sys.executable, str(ROOT / "tools/m2v-compile"), "--msl", str(CASE), "--out", str(td), "--cache", str(td / "cache")],
                           env=self.env, capture_output=True, text=True, timeout=600, check=False)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        r = subprocess.run([self.tools["SPIRV_VAL"], "--target-env", "vulkan1.3", str(td / "bfloat_forms.spv")],
                           capture_output=True, text=True, check=False)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_the_driver_respells_the_forms_of_the_case(self):
        out = pathlib.Path(self.dir.name) / "probe"
        r = subprocess.run([sys.executable, "-c", PROBE, str(ROOT / "sweep"), str(CASE), str(out)],
                           env=self.env, capture_output=True, text=True, timeout=600, check=False)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        got = json.loads(r.stdout.splitlines()[-1])
        self.assertEqual(got["row"], {"parse": "ok", "ir": "ok", "spv": "ok", "val": "ok", "error": ""})
        self.assertEqual(got["cl"].count("m2v_constant_value("), 3)
        self.assertIn("f = m2v::mk<bff::frag<bfloat> >(lo, hi);", got["cl"])
        self.assertIn("const bff::frag<float> wide = m2v::mk<bff::frag<float> >(", got["cl"])
        self.assertNotIn("bf)", got["cl"].split("namespace bff")[1])
        # a packed read is aligned to its element: two bytes, not the eight of an OpenCL vector of four ushorts
        self.assertRegex(got["ll"], r"load <4 x i16>, ptr addrspace\(1\) %\S+, align 2\b")


if __name__ == "__main__":
    unittest.main()
