#!/usr/bin/env python3
"""matmul2d tensor-destination domain checks: the emulated fragment decode in
MetalPerformancePrimitives.h tiles only the shapes the cooperative_tensor static_assert admits
(16/32-row tiles, 16-column bands, a whole simdgroup count) and never a packed uint4b destination.
Each case is a real clang compile of a kernel that calls matmul2d::run with a tensor destination:
accepted shapes must compile, rejected shapes must fail with a static_assert.

Compiler-side evidence only: -fsyntax-only proves the domain guard fires, not device numerics.
"""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
INC = ROOT / "include"

CLANG = os.environ.get("CLANG", "clang")
FLAGS = ["--target=spir64", "-x", "cl", "-cl-std=clc++2021", "-Xclang", "-finclude-default-header",
         "-cl-ext=-__opencl_c_generic_address_space", "-fsyntax-only", "-w", f"-I{INC}"]

SRC = """#include "metal_stdlib"
#include "MetalPerformancePrimitives/MetalPerformancePrimitives.h"
using namespace mpp::tensor_ops;
kernel void k(device float* a, device float* b, device {dptr} c) {{
  dextents<int,2> ea({k}, {m}), eb({n}, {k}), ec({n}, {m});
  tensor<float, dextents<int,2>, tensor_inline> ta(a, ea), tb(b, eb);
  tensor<{dtype}, dextents<int,2>, tensor_inline> tc(c, ec);
  constexpr auto d = matmul2d_descriptor({m}, {n}, {k}, false, false, false,
                                       matmul2d_descriptor::mode::multiply);
  matmul2d<d, {scope}> op;
  op.run(ta, tb, tc);
}}
"""


def compiles(m, n, k, scope="execution_simdgroup", dtype="float", dptr="float*"):
    src = SRC.format(m=m, n=n, k=k, scope=scope, dtype=dtype, dptr=dptr)
    with tempfile.NamedTemporaryFile("w", suffix=".cl", delete=False) as f:
        f.write(src)
        path = f.name
    try:
        r = subprocess.run([CLANG, *FLAGS, path], capture_output=True, text=True, timeout=120)
        return r.returncode == 0, r.stderr + r.stdout
    finally:
        os.unlink(path)


class Domain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if shutil.which(CLANG) is None and not os.path.exists(CLANG):
            raise unittest.SkipTest("clang not installed (set CLANG)")
        r = subprocess.run([CLANG, "--target=spir64", "-x", "cl", "-cl-std=clc++2021",
                            "-fsyntax-only", "-"], input="", capture_output=True, text=True)
        if r.returncode != 0:
            raise unittest.SkipTest("clang too old for the spir64 target")

    def assert_compiles(self, m, n, k, scope="execution_simdgroup", dtype="float", dptr="float*"):
        ok, out = compiles(m, n, k, scope, dtype, dptr)
        self.assertTrue(ok, f"m{m} n{n} k{k} {scope} {dtype} should compile:\n{out}")

    def assert_rejected(self, m, n, k, scope="execution_simdgroup", dtype="float", dptr="float*"):
        ok, out = compiles(m, n, k, scope, dtype, dptr)
        self.assertFalse(ok, f"m{m} n{n} k{k} {scope} {dtype} must not compile")
        self.assertIn("static assertion failed", out)

    def test_accepted_tiles_compile(self):
        for m, n, k, scope in [
            (16, 16, 16, "execution_simdgroup"),    # 16-row tile, one 16-col band
            (16, 64, 16, "execution_simdgroup"),    # 16-row tile, four 16-col bands
            (32, 16, 16, "execution_simdgroup"),    # 32-row tile
            (8, 16, 16, "execution_simdgroup"),     # single-band 8-row tile, N == lanes/2
            (32, 32, 16, "execution_simdgroups<2>"),  # 64 lanes: 16-row-per-group tile
            (16, 32, 16, "execution_simdgroups<2>"),  # 64 lanes: single-band 16xN, N % 32 == 0
        ]:
            with self.subTest(m=m, n=n, k=k, scope=scope):
                self.assert_compiles(m, n, k, scope)

    def test_rejected_tiles_fail_loud(self):
        for m, n, k, scope in [
            (48, 16, 16, "execution_simdgroup"),    # 48 rows: no 16/32-row tile
            (16, 24, 16, "execution_simdgroup"),    # 24 cols: not a whole 16-col band
            (16, 8, 16, "execution_simdgroup"),     # 8 cols: narrower than a band
            (64, 32, 16, "execution_simdgroups<2>"),  # 32-row tile needs one simdgroup
            (16, 16, 16, "execution_simdgroups<2>"),  # 64-lane single band needs N % 32 == 0
        ]:
            with self.subTest(m=m, n=n, k=k, scope=scope):
                self.assert_rejected(m, n, k, scope)

    def test_uint4b_destination_rejected(self):
        self.assert_rejected(16, 16, 16, dtype="uint4b_format", dptr="uint4b_format*")


if __name__ == "__main__":
    unittest.main()
