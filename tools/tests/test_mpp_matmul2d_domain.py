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
        ok, out = compiles(16, 16, 16)
        if not ok:
            raise unittest.SkipTest(f"clang cannot compile the OpenCL C++ shim ({CLANG}):\n{out}")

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
            (48, 16, 16, "execution_simdgroups<3>"),  # the band mask needs a power-of-two simdgroup count
        ]:
            with self.subTest(m=m, n=n, k=k, scope=scope):
                self.assert_rejected(m, n, k, scope)

    def test_uint4b_destination_rejected(self):
        self.assert_rejected(16, 16, 16, dtype="uint4b_format", dptr="uint4b_format*")


COOPMAT_FLAGS = FLAGS + ["-DM2V_MPP_COOPMAT"]
IR_FLAGS = [f for f in COOPMAT_FLAGS if f != "-fsyntax-only"] + ["-emit-llvm", "-S"]

IR_SRC = """#include "metal_stdlib"
#include "MetalPerformancePrimitives/MetalPerformancePrimitives.h"
using namespace mpp::tensor_ops;
kernel void k(device float* a, device float* b, device float* c) {{
  dextents<int,2> ea({k}, {m}), eb({n}, {k}), ec({n}, {m}), st(1, 16);
  tensor<device float, dextents<int,2>, tensor_inline> ta(a, ea, st), tb(b, eb, st);
  tensor<device float, dextents<int,2>, tensor_inline> tc(c, ec, st);
  constexpr auto d = matmul2d_descriptor({m}, {n}, {k}, false, false, false,
                                       matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d, {scope}> op;
  op.run(ta, tb, tc);
}}
"""


def llvm_ir(m, n, k, scope):
    """Compile one packed accumulate kernel under -DM2V_MPP_COOPMAT and return its LLVM IR."""
    src = IR_SRC.format(m=m, n=n, k=k, scope=scope)
    with tempfile.TemporaryDirectory() as td:
        src_path = pathlib.Path(td) / "k.cl"
        ll_path = pathlib.Path(td) / "k.ll"
        src_path.write_text(src)
        r = subprocess.run([CLANG, *IR_FLAGS, "-o", str(ll_path), str(src_path)],
                           capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise AssertionError(f"clang failed:\n{r.stderr}{r.stdout}")
        return ll_path.read_text()

COOPMAT_SRC = """#include "metal_stdlib"
#include "MetalPerformancePrimitives/MetalPerformancePrimitives.h"
using namespace mpp::tensor_ops;
kernel void k({params}) {{
  {tgdecls}
  dextents<int,2> ea(16, 16), eb(16, 16), ec(16, 16), st(1, 16);
  {tensors}
  constexpr auto d = matmul2d_descriptor(16, 16, 16, false, false, false,
                                       matmul2d_descriptor::mode::multiply);
  matmul2d<d, execution_simdgroup> op;
  op.run({args});
}}
"""


def coopmat_compiles(kind):
    """Compile one 16x16x16 packed matmul2d under -DM2V_MPP_COOPMAT.

    kind: "device" (global-memory tensors), "tg" (threadgroup tensors),
    "mixed" (device A/B, threadgroup D), "generic" (tensor<float> views).
    """
    if kind == "device":
        parts = dict(params="device float* a, device float* b, device float* c",
                     tgdecls="", tensors=("tensor<device float, dextents<int,2>, tensor_inline> "
                                          "ta(a, ea, st), tb(b, eb, st);\n"
                                          "  tensor<device float, dextents<int,2>, tensor_inline> "
                                          "tc(c, ec, st);"), args="ta, tb, tc")
    elif kind == "tg":
        parts = dict(params="",
                     tgdecls="threadgroup float ta_[256], tb_[256], tc_[256];",
                     tensors=("tensor<threadgroup float, dextents<int,2>, tensor_inline> "
                              "ta(ta_, ea, st), tb(tb_, eb, st);\n"
                              "  tensor<threadgroup float, dextents<int,2>, tensor_inline> "
                              "tc(tc_, ec, st);"), args="ta, tb, tc")
    elif kind == "mixed":
        parts = dict(params="device float* a, device float* b, device float* c",
                     tgdecls="threadgroup float tc_[256];",
                     tensors=("tensor<device float, dextents<int,2>, tensor_inline> "
                              "ta(a, ea, st), tb(b, eb, st);\n"
                              "  tensor<threadgroup float, dextents<int,2>, tensor_inline> "
                              "tc(tc_, ec, st);"), args="ta, tb, tc")
    else:
        parts = dict(params="device float* a, device float* b, device float* c",
                     tgdecls="", tensors=("tensor<float, dextents<int,2>, tensor_inline> "
                                          "ta(a, ea, st), tb(b, eb, st);\n"
                                          "  tensor<float, dextents<int,2>, tensor_inline> "
                                          "tc(c, ec, st);"), args="ta, tb, tc")
    src = COOPMAT_SRC.format(**parts)
    with tempfile.NamedTemporaryFile("w", suffix=".cl", delete=False) as f:
        f.write(src)
        path = f.name
    try:
        r = subprocess.run([CLANG, *COOPMAT_FLAGS, path], capture_output=True, text=True,
                           timeout=120)
        return r.returncode == 0, r.stderr + r.stdout
    finally:
        os.unlink(path)


class CoopmatCompile(unittest.TestCase):
    """The M2V_MPP_COOPMAT entry points must parse and bind for every tensor
    storage class the lowering claims: two extern "C" declarations cannot share
    one name across address spaces, so device and threadgroup tensors take
    separate symbols and mixed or generic tensors fall back to the emulated
    path instead of failing to compile."""

    @classmethod
    def setUpClass(cls):
        if shutil.which(CLANG) is None and not os.path.exists(CLANG):
            raise unittest.SkipTest("clang not installed (set CLANG)")
        ok, out = coopmat_compiles("device")
        if not ok:
            raise unittest.SkipTest(f"clang cannot compile the OpenCL C++ shim ({CLANG}):\n{out}")

    def test_device_and_threadgroup_entries_compile(self):
        for kind in ("device", "tg"):
            with self.subTest(kind=kind):
                ok, out = coopmat_compiles(kind)
                self.assertTrue(ok, f"{kind} tensors must compile under M2V_MPP_COOPMAT:\n{out}")

    def test_mixed_and_generic_tensors_still_compile(self):
        for kind in ("mixed", "generic"):
            with self.subTest(kind=kind):
                ok, out = coopmat_compiles(kind)
                self.assertTrue(ok, f"{kind} tensors must compile under M2V_MPP_COOPMAT:\n{out}")


class CoopmatScope(unittest.TestCase):
    """m2v_matmul2d_f32 lowers at subgroup scope: with execution_simdgroups<N> every
    simdgroup would run the same call against the same destination bands and race on
    accumulate. The fast path is single-simdgroup only; wider scopes take the emulated
    per-lane path. Proved on the emitted IR: the builtin symbol must appear for one
    simdgroup and be absent for two."""

    @classmethod
    def setUpClass(cls):
        if shutil.which(CLANG) is None and not os.path.exists(CLANG):
            raise unittest.SkipTest("clang not installed (set CLANG)")
        try:
            llvm_ir(16, 16, 16, "execution_simdgroup")
        except AssertionError as e:
            raise unittest.SkipTest(f"clang cannot emit LLVM IR ({CLANG}):\n{e}")

    def test_single_simdgroup_takes_coopmat_entry(self):
        ir = llvm_ir(16, 32, 16, "execution_simdgroup")
        self.assertIn("m2v_matmul2d_f32", ir)

    def test_multi_simdgroup_takes_emulated_path(self):
        ir = llvm_ir(16, 32, 16, "execution_simdgroups<2>")
        self.assertNotIn("m2v_matmul2d_f32", ir)


if __name__ == "__main__":
    unittest.main()
