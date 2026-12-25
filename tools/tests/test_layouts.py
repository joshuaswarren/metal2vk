#!/usr/bin/env python3
"""The layouts Metal gives its packed and bfloat vectors, and tensors with their extents written in the type.

  Layout     clang evaluates the sizes, the alignments and the member offsets for the SPIR target. A host fills these structs by
             Metal's rules, so a member at another offset is read wrong without any error. The expected numbers are written out
             here from the Metal specification's tables: a packed vector has the alignment of its element, and a vector of three
             has the size of a vector of four. Needs CLANG, version 22 or later.
  Packed     cases/packed_vectors.metal on this machine, on bytes laid out by hand: a member or an element at another offset gives other
             numbers, and a write that is too wide reaches the next triple. Needs CLANG and a C++ compiler.
  Extents    cases/static_extents.metal on this machine: one product through `extents<int, W, H>` and the same through dextents.
             Both must equal the reference and leave every element outside the destination alone. Needs CLANG and a C++ compiler.
  FrontDoor  tools/m2v-compile on those cases gives spirv-val clean modules. Needs CLANG, OPT and CLSPV.

None of this is a GPU run. A missing tool skips its layer, or fails it when M2V_REQUIRE_E2E is set.
"""
import os
import pathlib
import random
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CASE = ROOT / "cases" / "static_extents.metal"
PACKED_CASE = ROOT / "cases" / "packed_vectors.metal"
sys.path.insert(0, str(HERE))
import test_coopmat_epilogue as harness

SPIR = ["--target=spir", "-x", "cl", "-cl-std=clc++2021", "-Xclang", "-finclude-default-header", "-cl-ext=-__opencl_c_generic_address_space",
        "-w", "-fsyntax-only", f"-I{ROOT / 'include'}"]

# type: (size, alignment)
ELEMENTS = {"char": 1, "uchar": 1, "short": 2, "ushort": 2, "int": 4, "uint": 4, "half": 2, "bfloat": 2, "float": 4}
PACKED = {spelling.format(ty, n): (n * size, size) for ty, size in ELEMENTS.items() for n in (2, 3, 4)
          for spelling in ("packed_{}{}", "packed_vec<{}, {}>")}
SIZES = {"bfloat": 2, "bfloat2": 4, "bfloat3": 8, "bfloat4": 8, "half2": 4, "half3": 8, "half4": 8, "float3": 16, "uint3": 16}


def compiles(text):
    return parses("#include <metal_stdlib>\nusing namespace metal;\n" + text)


def parses(text):
    with tempfile.TemporaryDirectory() as td:
        src = pathlib.Path(td) / "k.cl"
        src.write_text(text)
        r = subprocess.run([harness.tool("CLANG", "clang"), *SPIR, str(src)], capture_output=True, text=True, timeout=300, check=False)
    return r.returncode == 0, r.stderr


def require_spir_bfloat():
    """Skip, or fail under M2V_REQUIRE_E2E, on a clang without __bf16 for the SPIR target or without constant vector elements. It is asked
    without the shim, so that a broken shim fails the checks and does not skip them."""
    ok, err = parses("typedef __bf16 b;\nconstant constexpr uint2 V = {1u, 2u};\nstatic_assert(V.y == 2u && sizeof(b) == 2);")
    if not ok:
        if os.environ.get("M2V_REQUIRE_E2E"):
            raise AssertionError(err)
        raise unittest.SkipTest("this clang has no __bf16 for SPIR, or no constant vector elements (clang 22 has both)")


class Layout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_spir_bfloat()

    def test_a_packed_vector_is_aligned_to_its_element(self):
        lines = []
        for i, (ty, (size, align)) in enumerate(PACKED.items()):
            # after one byte, the member is at the next multiple of its element's size, and an array of them has no gaps
            lines += [f"struct S{i} {{ uchar tag; {ty} v; }};",
                      f"static_assert(sizeof({ty}) == {size} && alignof({ty}) == {align} && sizeof({ty}[3]) == {3 * size});",
                      f"static_assert(__builtin_offsetof(S{i}, v) == {align} && sizeof(S{i}) == {align + size});"]
        lines += ["struct Args { float scale; packed_float2 origin; uint n; packed_half4 bias; ushort k; packed_uint4 ids; };",
                  "static_assert(__builtin_offsetof(Args, origin) == 4 && __builtin_offsetof(Args, n) == 12);",
                  "static_assert(__builtin_offsetof(Args, bias) == 16 && __builtin_offsetof(Args, k) == 24);",
                  "static_assert(__builtin_offsetof(Args, ids) == 28 && sizeof(Args) == 44);"]
        ok, err = compiles("\n".join(lines))
        self.assertTrue(ok, err[-3000:])

    def test_packed_vectors_convert_and_copy(self):
        # in and out of the plain vector, between address spaces, by element, and in the constructors of longer vectors
        lines = []
        for ty in ELEMENTS:
            wide = f"{ty}3" if ty != "bfloat" else "bfloat3"
            lines += [f"kernel void k_{ty}(device packed_{ty}3* p, threadgroup packed_{ty}3* t, constant packed_{ty}3& c, uint i) {{",
                      f"  {wide} v = {wide}(p[i]); p[i] = packed_{ty}3(v); t[0] = p[i]; p[i + 1] = t[0]; packed_{ty}3 own = p[i];",
                      f"  own[0] = c[1]; p[i + 2] = own; p[i + 3] = packed_{ty}3({ty}(1), {ty}(2), {ty}(3)); p[i][2] = own[0];",
                      f"  packed_{ty}2 two = packed_{ty}2({ty}(1), {ty}(2)); p[i + 4][0] = two[1]; p[i + 5] = v; }}"]
        lines += ["kernel void longer(device packed_float3* p, device float4* o) { o[0] = float4(p[0], 1.0f); p[1] = o[0].xyz * 2.0f; }"]
        ok, err = compiles("\n".join(lines))
        self.assertTrue(ok, err[-3000:])

    def test_a_bfloat_vector_has_the_size_of_the_half_one(self):
        ok, err = compiles("\n".join(f"static_assert(sizeof({ty}) == {n} && sizeof({ty}[5]) == {5 * n});" for ty, n in SIZES.items()))
        self.assertTrue(ok, err[-3000:])

    def test_bits_move_between_half_and_bfloat_vectors(self):
        ok, err = compiles("kernel void k(device bfloat3* b, device half3* h, device uint2* w) {\n"
                           "  h[0] = as_type<half3>(bfloat3(b[1]));\n  w[0] = as_type<uint2>(bfloat4(1.0f));\n}\n")
        self.assertTrue(ok, err[-3000:])

    def test_a_table_of_vectors_is_a_constant(self):
        ok, err = compiles("constant constexpr uint2 PAIRS[3] = {uint2(0x8080u, 1u), uint2(7u), uint2(0u, 0x10001u)};\n"
                           "constant constexpr float4 ROW = float4(1.0f, -2.0f, 0.5f, 4.0f);\n"
                           "static_assert(PAIRS[0].x == 0x8080u && PAIRS[1].y == 7u && PAIRS[2].y == 0x10001u && ROW.y == -2.0f);\n"
                           "kernel void k(device uint2* o, uint i) { o[0] = PAIRS[i & 1u]; }")
        self.assertTrue(ok, err[-3000:])

    def test_a_wrong_offset_is_seen(self):
        ok, err = compiles("struct S { float a; packed_float2 b; };\nstatic_assert(__builtin_offsetof(S, b) == 8);")
        self.assertFalse(ok)
        self.assertIn("static assertion failed", err)

    def test_a_dynamic_extent_in_the_type_is_refused(self):
        text = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n"
        ok, err = compiles(text + "kernel void k(device int* o) { extents<int, 4, 16> e; o[0] = e[0] * 100 + e[1]; }")
        self.assertTrue(ok, err[-3000:])
        ok, err = compiles(text + "kernel void k(device int* o) { extents<int, 4, dynamic_extent> e; o[0] = e[0]; }")
        self.assertFalse(ok)
        self.assertIn("a dynamic extent needs dextents", err)


# The compiler's float-to-bfloat narrowing, which x86 calls to move a bfloat. Nearest even, and a NaN keeps its upper 16 bits.
BF16_NARROWING = r"""
extern "C" _Float16 __truncsfbf2(float f) {
  unsigned u; __builtin_memcpy(&u, &f, 4);
  const unsigned short b = (u & 0x7FFFFFFFu) > 0x7F800000u ? u >> 16 : (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
  _Float16 r; __builtin_memcpy(&r, &b, 2); return r;
}
"""
PACKED_DRIVER = BF16_NARROWING + r"""
#include <cstdio>
#include <vector>
typedef unsigned uint;
extern "C" void packed_rows(const void* p, const void* x, void* out, void* steps, uint i);
int main(int, char** argv) {
  alignas(16) char p[36], x[48];
  if (fread(p, 1, 36, stdin) != 36 || fread(x, 1, 48, stdin) != 48) return 2;
  std::vector<unsigned char> out(96, 0xEE), steps(48, 0xEE);
  for (uint i = 0; i < 8; i++) packed_rows(p, x, out.data(), steps.data(), i);
  fwrite(out.data(), 1, 96, stdout);
  fwrite(steps.data(), 1, 48, stdout);
}
"""


class Packed(unittest.TestCase):
    def test_every_byte_is_where_metal_has_it(self):
        require_spir_bfloat()
        tag, bias, scale, origin, step, count = 0.5, (1.0, 2.0, 4.0, 8.0), 2.0, (100.0, 200.0, 300.0), (0.25, 0.75, 9.0), 6
        x = [[float(3 * i + k - 7) for k in range(3)] for i in range(8)]
        args = struct.pack("<e4e2xf3f3eH", tag, *bias, scale, *origin, *step, count)
        self.assertEqual(len(args), 36)
        raw = args + b"".join(struct.pack("<f", v)[2:] for row in x for v in row)  # small whole numbers: exact in bfloat
        with tempfile.TemporaryDirectory() as td:
            exe = harness.build_shim(pathlib.Path(td), PACKED_CASE.read_text(), PACKED_DRIVER)["emulated"]
            r = subprocess.run([str(exe)], input=raw, capture_output=True, timeout=120, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = b"".join(struct.pack("<3f", *(v * scale + o for v, o in zip(row, origin))) for row in x[:count])
        steps = b"".join(struct.pack("<3e", step[0] + bias[i & 3], step[1], tag) for i in range(count))
        self.assertEqual(r.stdout[:96].hex(" ", 12), out.ljust(96, b"\xEE").hex(" ", 12))
        self.assertEqual(r.stdout[96:].hex(" ", 6), steps.ljust(48, b"\xEE").hex(" ", 6))


class Extents(unittest.TestCase):
    A, B, D = (48, 32), (20, 48), (24, 40)  # (width, rows) of the case's tensors

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        names = ("static_extents", "dynamic_extents")
        driver = harness.DRIVER.replace("@DECLS@", "\n".join(f"void {n}(float*, float*, float*);" for n in names))
        driver = driver.replace("@CALLS@", "\n".join(f'      if (!std::strcmp(argv[1], "{n}")) {n}(a, b, d);' for n in names))
        cls.exe = harness.build_shim(pathlib.Path(cls.dir.name), CASE.read_text(), driver)

    def test_both_products_equal_the_reference(self):
        rng = random.Random(3)
        a, b, d = ([float(rng.randrange(-64, 65)) for _ in range(w * h)] for w, h in (self.A, self.B, self.D))
        want = list(d)
        for r in range(16):
            for c in range(16):  # whole numbers far below 2^24: exact in float
                want[(20 + r) * 24 + 8 + c] = sum(a[(8 + r) * 48 + 16 + k] * b[(32 + k) * 20 + 4 + c] for k in range(16))
        raw = struct.pack(f"<{len(a) + len(b) + len(d)}f", *a, *b, *d)
        for path, lanes in (("coopmat", 1), ("emulated", 32)):
            for name in ("static_extents", "dynamic_extents"):
                with self.subTest(path=path, kernel=name):
                    r = subprocess.run([str(self.exe[path]), name, str(len(a)), str(len(b)), str(len(d)), "0", "1", str(lanes)],
                                       input=raw, capture_output=True, timeout=120, check=False)
                    self.assertEqual(r.returncode, 0, r.stderr)
                    self.assertEqual([float(x) for x in r.stdout.split()[1:]], want)


class FrontDoor(unittest.TestCase):
    def test_the_kernels_are_valid_spirv(self):
        clang, opt, clspv = (harness.tool(*t) for t in (("CLANG", "clang"), ("OPT", "opt"), ("CLSPV", "clspv")))
        val = harness.tool("SPIRV_VAL", "spirv-val")
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, CLANG=clang, OPT=opt, CLSPV=clspv,
                       PATH=os.pathsep.join([str(pathlib.Path(val).parent), os.environ["PATH"]]))
            for case, name in ((CASE, "static_extents"), (CASE, "dynamic_extents"), (PACKED_CASE, "packed_rows")):
                r = subprocess.run([sys.executable, str(ROOT / "tools/m2v-compile"), "--msl", str(case), "--name", name, "--out", td,
                                    "--cache", str(pathlib.Path(td) / "cache")], env=env, capture_output=True, text=True, timeout=600,
                                   check=False)
                spv = pathlib.Path(td) / f"{name}.spv"
                self.assertTrue(spv.exists(), r.stdout + r.stderr)
                v = subprocess.run([val, "--target-env", "vulkan1.3", str(spv)], capture_output=True, text=True, check=False)
                self.assertEqual(v.returncode, 0, v.stdout + v.stderr)


if __name__ == "__main__":
    unittest.main()
