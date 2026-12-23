#!/usr/bin/env python3
"""int8/uint8 matmul2d into int32, four layers:

  Emitted   every m2v_coopmat.emit_int8 module is spirv-val clean (vulkan1.3) and computes exact int32 results when a small
            interpreter executes it. The interpreter sign-extends a component only when the multiply's Cooperative Matrix
            Operands say so: spirv-val accepts a module with the wrong bits, and only the numbers show it.
  Types     the 8-bit combinations Metal's matmul2d takes compile, the others fail with the shim's own message.
  Shim      MetalPerformancePrimitives.h compiled for this machine and run, cooperative-matrix path and per-lane emulation,
            against exact integers, with sums that fp32 cannot hold.
  EndToEnd  clang -> patched clspv -> spirv-val on cases/coopmat_int8.cl. Needs CLANG, OPT and CLSPV.

None of this is a GPU run. Tools and skips as in test_coopmat_epilogue.py.
"""
import itertools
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
sys.path[:0] = [str(HERE), str(HERE.parent)]
import m2v_coopmat as mc  # noqa: E402
import test_coopmat_epilogue as harness  # noqa: E402

BIG = (1 << 24) + 1  # the first integer fp32 cannot hold


def wrap(x):
    """x as int32, modulo 2^32."""
    return (x + (1 << 31)) % (1 << 32) - (1 << 31)


def operand(count, signed, seed):
    """8-bit values with both extremes in them."""
    r = random.Random(seed)
    lo, hi = (-128, 127) if signed else (0, 255)
    return [r.choice((lo, hi, r.randint(lo, hi))) for _ in range(count)]


def accumulator(count, seed):
    r = random.Random(seed)
    return [r.choice((BIG, -BIG, 2**31 - 1, -2**31, r.randint(-1000, 1000))) for _ in range(count)]


def expected(a, b, d, m, n, k, ta=False, tb=False, acc=False):
    out = []
    for r, c in itertools.product(range(m), range(n)):
        x = d[r * n + c] if acc else 0
        for i in range(k):
            x += a[i * m + r if ta else r * k + i] * b[c * k + i if tb else i * n + c]
        out.append(wrap(x))
    return out


def execute(blob, a, b, d):
    """Run an emit_int8 module (straight-line code) on lists of integers; d is updated in place."""
    words = struct.unpack(f"<{len(blob) // 4}I", blob)
    memory = {0: [x & 0xFF for x in a], 1: [x & 0xFF for x in b], 2: [x & 0xFFFFFFFF for x in d]}
    width, matrix, val = {}, {}, {}
    i = 5
    while i < len(words):
        n, op = words[i] >> 16, words[i] & 0xFFFF
        o = words[i + 1:i + n]
        i += n
        if op == mc.OpTypeInt:
            width[o[0]] = o[1]
        elif op == mc.OpTypeCooperativeMatrixKHR:
            matrix[o[0]] = width[o[1]]
        elif op == mc.OpDecorate and o[1] == 33:
            val[o[0]] = o[2]
        elif op == mc.OpConstant:
            val[o[1]] = o[2]
        elif op == mc.OpConstantNull:
            val[o[1]] = ([0] * 256, matrix[o[0]])
        elif op == mc.OpAccessChain:
            val[o[1]] = (memory[val[o[2]]], val[o[-1]])
        elif op == mc.OpCooperativeMatrixLoadKHR:
            (mem, at), col, stride = val[o[2]], val[o[3]], val[o[4]]
            val[o[1]] = ([mem[at + (c * stride + r if col else r * stride + c)] for r in range(16) for c in range(16)],
                         matrix[o[0]])
        elif op == mc.OpCooperativeMatrixStoreKHR:
            (mem, at), (v, _), stride = val[o[0]], val[o[1]], val[o[3]]
            for r, c in itertools.product(range(16), range(16)):
                mem[at + r * stride + c] = v[r * 16 + c]
        elif op == mc.OpCooperativeMatrixMulAddKHR:
            mask = o[5] if len(o) > 5 else 0
            x, y, z = ([e - (1 << w) if mask & bit and e >> (w - 1) else e for e in v]
                       for (v, w), bit in zip((val[t] for t in o[2:5]), (mc.SIGNED_A, mc.SIGNED_B, mc.SIGNED_C)))
            val[o[1]] = ([(z[r * 16 + c] + sum(x[r * 16 + t] * y[t * 16 + c] for t in range(16))) & 0xFFFFFFFF
                          for r in range(16) for c in range(16)], matrix[o[0]])
    d[:] = [wrap(x) for x in memory[2]]


SHAPES = [dict(n=n, k=k, signed=signed, transpose_a=ta, transpose_b=tb, accumulate=acc)
          for n in (16, 32) for k in (16, 128) for signed in (True, False)
          for ta in (False, True) for tb in (False, True) for acc in (False, True)]


def multiplies(blob):
    """The operand words of every OpCooperativeMatrixMulAddKHR."""
    words, found, i = struct.unpack(f"<{len(blob) // 4}I", blob), [], 5
    while i < len(words):
        n = words[i] >> 16
        if words[i] & 0xFFFF == mc.OpCooperativeMatrixMulAddKHR:
            found.append((i, words[i + 1:i + n]))
        i += n
    return found


class Emitted(unittest.TestCase):
    def test_every_shape_validates(self):
        val = harness.tool("SPIRV_VAL", "spirv-val")
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "m.spv"
            for shape in SHAPES:
                with self.subTest(**shape):
                    path.write_bytes(mc.emit_int8(**shape))
                    r = subprocess.run([val, "--target-env", "vulkan1.3", str(path)], capture_output=True, text=True)
                    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_every_shape_computes_exact_int32(self):
        for shape in SHAPES:
            with self.subTest(**shape):
                n, k, signed = shape["n"], shape["k"], shape["signed"]
                a, b, d = operand(16 * k, signed, 1), operand(k * n, signed, 2), accumulator(16 * n, 3)
                want = expected(a, b, d, 16, n, k, shape["transpose_a"], shape["transpose_b"], shape["accumulate"])
                execute(mc.emit_int8(**shape), a, b, d)
                self.assertEqual(d, want)

    def test_signedness_operands(self):
        signs = mc.SIGNED_A | mc.SIGNED_B | mc.SIGNED_C | mc.SIGNED_RESULT
        for signed, want in ((True, signs), (False, mc.SIGNED_C | mc.SIGNED_RESULT)):
            found = multiplies(mc.emit_int8(n=32, k=48, signed=signed))
            self.assertEqual([o[5] for _, o in found], [want] * 6)  # never SATURATING

    def test_a_wrong_sign_bit_changes_the_numbers(self):
        a, b, d = operand(256, True, 1), operand(256, True, 2), [0] * 256
        want = expected(a, b, d, 16, 16, 16)
        for bit in (mc.SIGNED_A, mc.SIGNED_B):
            words = list(struct.unpack("<%dI" % (len(mc.emit_int8()) // 4), mc.emit_int8()))
            (at, o), = multiplies(mc.emit_int8())
            words[at + len(o)] &= ~bit
            got = list(d)
            execute(struct.pack("<%dI" % len(words), *words), a, b, got)
            self.assertNotEqual(got, want)

    def test_rejects_unsupported_shapes(self):
        for bad in (dict(n=8), dict(n=64), dict(k=8), dict(k=0), dict(k=40)):
            with self.subTest(**bad), self.assertRaises(ValueError):
                mc.emit_int8(**bad)


# (name, M, N, K, transposeA, transposeB, accumulate, element, simdgroups, takes the tiles); the descriptor of an rt_ kernel
# leaves K dynamic, so it comes from the tensors and the kernel is emulated
KERNELS = [
    ("s8_plain", 16, 16, 16, 0, 0, 0, "char", 1, True),
    ("s8_group128_acc", 16, 32, 128, 0, 1, 1, "char", 1, True),
    ("s8_ta_acc", 32, 16, 32, 1, 0, 1, "char", 1, True),
    ("s8_k2048", 16, 16, 2048, 0, 1, 0, "char", 1, True),       # -128 * -128 * 2048 = 2^25
    ("s8_k24", 16, 16, 24, 0, 0, 1, "char", 1, False),          # K is no multiple of 16: emulated
    ("u8_plain_acc", 16, 16, 16, 0, 0, 1, "uchar", 1, True),
    ("u8_rows2", 32, 16, 32, 0, 0, 0, "uchar", 2, True),
    ("u8_bands2_tatb", 16, 64, 16, 1, 1, 1, "uchar", 2, True),
    ("u8_u4", 16, 32, 64, 0, 1, 1, "uint4b_format", 1, False),  # uint8 x uint4b: no 4-bit component type, emulated
    ("rt_s8_acc", 16, 32, 48, 0, 1, 1, "char", 1, False),
    ("rt_u8_ta", 32, 16, 40, 1, 0, 0, "uchar", 2, False),
    ("rt_u8_u4", 16, 16, 32, 0, 1, 0, "uint4b_format", 1, False),
]

KERNEL = """
kernel void {name}(device {a}* a, device uchar* b, device int* d) {{
  tensor<device {a}, dextents<int, 2>, tensor_inline> ta(a, dextents<int, 2>({ax}, {ay}));
  tensor<device {b}, dextents<int, 2>, tensor_inline> tb((device {b}*)b, dextents<int, 2>({bx}, {by}));
  tensor<device int, dextents<int, 2>, tensor_inline> td(d, dextents<int, 2>({n}, {m}));
  constexpr auto desc = matmul2d_descriptor({m}, {n}, {dk}, {ta}, {tb}, false, matmul2d_descriptor::mode::{mode});
  matmul2d<desc, {scope}> op;
  op.run(ta, tb, td);
}}
"""

DRIVER = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
typedef unsigned uint;
typedef unsigned char uchar;
static uint lane, group;
static int tiles;
uint get_sub_group_local_id() { return lane; }
uint get_sub_group_id() { return group; }
float fma(float a, float b, float c) { return a * b + c; }
float exp(float x) { return x; }
float fabs(float x) { return x; }
static uint T[16][16];
#define EACH for (int r = 0; r < 16; r++) for (int c = 0; c < 16; c++)
template <typename E> static void mma(const E* a, uint la, const E* b, uint lb, uint fl) {
  EACH for (int k = 0; k < 16; k++)
    T[r][c] += (uint)((int)(fl & 1 ? a[k * la + r] : a[r * la + k]) * (int)(fl & 2 ? b[c * lb + k] : b[k * lb + c]));
}
extern "C" {
void m2v_cm16i_zero() { std::memset(T, 0, sizeof T); }
void m2v_cm16i_load(const int* p, uint s) { EACH T[r][c] = (uint)p[r * s + c]; }
void m2v_cm16i_mma_s8(const signed char* a, uint la, const signed char* b, uint lb, uint fl) { mma(a, la, b, lb, fl); }
void m2v_cm16i_mma_u8(const uchar* a, uint la, const uchar* b, uint lb, uint fl) { mma(a, la, b, lb, fl); }
void m2v_cm16i_store(int* p, uint s) { tiles++; EACH p[r * s + c] = (int)T[r][c]; }
@DECLS@
}
int main(int, char** argv) {
  static uchar a[1 << 16], b[1 << 16];
  static int d[1 << 14];
  const int n[3] = {atoi(argv[2]), atoi(argv[3]), atoi(argv[4])};
  if (fread(a, 1, n[0], stdin) != (size_t)n[0] || fread(b, 1, n[1], stdin) != (size_t)n[1] ||
      fread(d, 4, n[2], stdin) != (size_t)n[2]) return 2;
  for (group = 0; group < (uint)atoi(argv[5]); group++)
    for (lane = 0; lane < (uint)atoi(argv[6]); lane++) {
@CALLS@
    }
  printf("%d\n", tiles);
  for (int i = 0; i < n[2]; i++) printf("%d\n", d[i]);
}
"""


# A 4-bit element is one nibble in a float product as well: the low one used to bring its neighbour's bits along.
NIBBLES = """
kernel void f32_u4(device uchar* a, device uchar* b, device int* d) {
  typedef dextents<int, 2> E;
  tensor<device float, E, tensor_inline> ta((device float*)a, E(16, 16)), td((device float*)d, E(16, 16));
  tensor<device uint4b_format, E, tensor_inline> tb((device uint4b_format*)b, E(16, 16));
  constexpr auto desc = matmul2d_descriptor(16, 16, 16, false, false, false);
  matmul2d<desc, execution_simdgroup> op;
  op.run(ta, tb, td);
}
"""


def kernel_source():
    return NIBBLES + "".join(KERNEL.format(
        name=name, m=m, n=n, dk="dynamic_length_v<int>" if name.startswith("rt_") else k,
        a="uchar" if e == "uint4b_format" else e, b=e, ta="true" if ta else "false",
        tb="true" if tb else "false", ax=m if ta else k, ay=k if ta else m, bx=k if tb else n, by=n if tb else k,
        mode="multiply_accumulate" if acc else "multiply",
        scope="execution_simdgroup" if sg == 1 else f"execution_simdgroups<{sg}>")
        for name, m, n, k, ta, tb, acc, e, sg, _ in KERNELS)


class Shim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        names = [k[0] for k in KERNELS] + ["f32_u4"]
        cls.exe = harness.build_shim(pathlib.Path(cls.dir.name), kernel_source(), DRIVER.replace(
            "@DECLS@", "\n".join(f"void {n}(uchar*, uchar*, int*);" for n in names)).replace(
            "@CALLS@", "\n".join(f'      if (!strcmp(argv[1], "{n}")) {n}(a, b, d);' for n in names)),
            coopmat="-DM2V_MPP_COOPMAT_I8")

    def check(self, path):
        for name, m, n, k, ta, tb, acc, e, sg, tiled in KERNELS:
            with self.subTest(path=path, kernel=name):
                signed = e == "char"
                a, b, d = operand(m * k, signed, 5), operand(k * n, signed, 6), accumulator(m * n, 7)
                if name == "s8_k2048":
                    a, b = [-128] * len(a), [-128] * (len(b) - 1) + [-127]
                raw_b = b
                if e == "uint4b_format":
                    b = [x & 15 for x in b]
                    raw_b = [lo | hi << 4 for lo, hi in zip(b[::2], b[1::2])]
                raw = b"".join(struct.pack(f"<{len(x)}B", *(v & 0xFF for v in x)) for x in (a, raw_b))
                raw += struct.pack(f"<{len(d)}i", *d)
                use_tiles = path == "coopmat" and tiled
                r = subprocess.run([str(self.exe[path]), name, str(len(a)), str(len(raw_b)), str(len(d)), str(sg),
                                    "1" if use_tiles else "32"], input=raw, capture_output=True, timeout=60)
                self.assertEqual(r.returncode, 0, r.stderr)
                tiles, *got = map(int, r.stdout.split())
                self.assertEqual(tiles, m * n // 256 if use_tiles else 0)
                self.assertEqual(got, expected(a, b, d, m, n, k, ta, tb, acc))

    def test_cooperative_matrix_path_is_exact(self):
        self.check("coopmat")

    def test_emulated_path_is_exact(self):
        self.check("emulated")

    def test_a_4_bit_element_is_one_nibble(self):
        b = operand(256, False, 9)
        b = [x & 15 for x in b]
        identity = struct.pack("<256f", *(float(i % 17 == 0) for i in range(256)))
        raw = identity + bytes(lo | hi << 4 for lo, hi in zip(b[::2], b[1::2])) + bytes(1024)
        for path in self.exe:
            r = subprocess.run([str(self.exe[path]), "f32_u4", "1024", "128", "256", "1", "32"], input=raw,
                               capture_output=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            got = struct.unpack("<256f", struct.pack("<256i", *map(int, r.stdout.split()[1:])))
            self.assertEqual(list(got), b)


class Types(unittest.TestCase):
    SRC = """#include "metal_stdlib"
#include "MetalPerformancePrimitives/MetalPerformancePrimitives.h"
using namespace metal;
using namespace mpp::tensor_ops;
kernel void k(device {a}* a, device {b}* b, device {d}* d) {{
  typedef dextents<int, 2> E;
  tensor<device {a}, E, tensor_inline> ta(a, E(16, 16));
  tensor<device {b}, E, tensor_inline> tb(b, E(16, 16));
  tensor<device {d}, E, tensor_inline> td(d, E(16, 16));
  constexpr auto desc = matmul2d_descriptor(16, 16, 16, false, false, false);
  matmul2d<desc, execution_simdgroup> op;
  {run}
}}
"""
    TENSOR = "op.run(ta, tb, td);"
    COOPERATIVE = "auto c = op.get_destination_cooperative_tensor<{a}, {b}, {d}>(); op.run(ta, tb, c); d[0] = c[0];"
    RIGHT = "auto r = op.get_right_input_cooperative_tensor<{a}, {b}, {d}>(); r[0] = b[0]; op.run(ta, r, td);"

    @classmethod
    def setUpClass(cls):
        cls.clang = harness.tool("CLANG", "clang")
        ok, out = cls.compiles("float", "float", "float", cls.TENSOR)
        if not ok and not os.environ.get("M2V_REQUIRE_E2E"):
            raise unittest.SkipTest(f"{cls.clang} cannot parse the shim:\n{out[-1000:]}")

    @classmethod
    def compiles(cls, a, b, d, run):
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "k.cl"
            path.write_text(cls.SRC.format(a=a, b=b, d=d, run=run.format(a=a, b=b, d=d)))
            r = subprocess.run([cls.clang, "--target=spir64", "-x", "cl", "-cl-std=clc++2021", "-Xclang",
                                "-finclude-default-header", "-cl-ext=-__opencl_c_generic_address_space", "-fsyntax-only",
                                "-w", "-DM2V_MPP_COOPMAT", "-DM2V_MPP_COOPMAT_I8", f"-I{ROOT / 'include'}", str(path)],
                               capture_output=True, text=True, timeout=120)
            return r.returncode == 0, r.stdout + r.stderr

    def test_the_combinations_metal_documents_compile(self):
        for run, types in itertools.product((self.TENSOR, self.COOPERATIVE, self.RIGHT), (
                ("char", "char", "int"), ("uchar", "uchar", "int"), ("uchar", "uint4b_format", "int"),
                ("int8_t", "int8_t", "int32_t"), ("uint8_t", "uint8_t", "int32_t"), ("float", "float", "float"))):
            with self.subTest(types=types, run=run):
                ok, out = self.compiles(*types, run)
                self.assertTrue(ok, out)

    def test_other_integer_combinations_are_refused(self):
        sources = "matmul2d to int32_t takes"
        for run, (types, message) in itertools.product((self.TENSOR, self.COOPERATIVE), (
                (("char", "uchar", "int"), sources), (("uchar", "char", "int"), sources),
                (("char", "uint4b_format", "int"), sources), (("uint4b_format", "uchar", "int"), sources),
                (("float", "char", "int"), sources), (("char", "half", "int"), sources), (("int", "int", "int"), sources),
                (("uchar", "uchar", "uint"), "integer destinations are int32_t only"),
                (("char", "char", "short"), "integer destinations are int32_t only"),
                (("char", "char", "char"), "integer destinations are int32_t only"))):
            with self.subTest(types=types, run=run):
                ok, out = self.compiles(*types, run)
                self.assertFalse(ok, f"{types} must not compile")
                self.assertIn(message, out)


class EndToEnd(unittest.TestCase):
    def test_patched_clspv_emits_the_int8_tiles(self):
        with tempfile.TemporaryDirectory() as td:
            text = harness.compile_case(td, "coopmat_int8", "-DM2V_MPP_COOPMAT_I8")
        name = dict(re.findall(r'OpEntryPoint GLCompute (%\S+) "(\w+)"', text))
        bodies = {name[b.split(" = OpFunction ")[0].split()[-1]]: b for b in re.split(r"(?=%\S+ = OpFunction )", text)[1:]}
        self.assertEqual(set(bodies), {"i8_group128_acc", "u8_rows_x2", "i8_acc_tg", "i8_scale_index"})
        signs = [f"Matrix{x}SignedComponentsKHR" for x in ("A", "B", "C", "Result")]
        for kernel, want in (("i8_group128_acc", signs), ("i8_acc_tg", signs), ("u8_rows_x2", signs[2:])):
            found = re.findall(r"OpCooperativeMatrixMulAddKHR (.*)", bodies[kernel])
            self.assertTrue(found, f"{kernel} fell back to the emulation")
            for line in found:
                self.assertEqual(line.split()[-1], "|".join(want), kernel)
            self.assertIn("OpCooperativeMatrixStoreKHR", bodies[kernel])
        # accumulate loads the tile from D first; multiply starts from the null matrix
        self.assertNotIn("OpCooperativeMatrix", bodies["i8_scale_index"])
        types = re.findall(r"OpTypeCooperativeMatrixKHR (%\S+) ", text)
        self.assertEqual(sorted(types), ["%uchar", "%uchar", "%uint"])
        # clspv declares no 8-bit storage capability for any module; m2v-run.c turns the device feature on
        for word in ("OpCapability Int8", "OpCapability CooperativeMatrixKHR", "OpMemoryModel Logical Vulkan"):
            self.assertIn(word, text)
        self.assertNotIn(" Coherent", text)


if __name__ == "__main__":
    unittest.main()
