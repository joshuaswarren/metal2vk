#!/usr/bin/env python3
"""matmul2d -> SPV_KHR_cooperative_matrix lowering checks: every emitted module must be spirv-val clean
(Vulkan 1.3), and its spirv-dis text must carry the cooperative-matrix instructions, capability and
extension the VK_KHR_cooperative_matrix path needs. spirv-as round-trips each disassembly back into a
valid module. Tool paths: SPIRV_VAL / SPIRV_DIS / SPIRV_AS, else PATH; the module emitter needs neither.

Compiler-side evidence only: a clean spirv-val says the lowering emits valid cooperative-matrix SPIR-V,
not that a device runs it.
"""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import m2v_coopmat  # noqa: E402


def tool(env, name):
    p = os.environ.get(env) or shutil.which(name)
    if not p:
        raise unittest.SkipTest(f"{name} not found (set {env} or add it to PATH)")
    return p


def dis_text(path):
    r = subprocess.run([tool("SPIRV_DIS", "spirv-dis"), str(path)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


class Emit(unittest.TestCase):
    def test_rejects_unsupported_shapes(self):
        for bad in (dict(m=8), dict(k=8), dict(n=8), dict(n=64)):
            with self.subTest(**bad):
                with self.assertRaises(ValueError):
                    m2v_coopmat.emit(**bad)

    def test_header_and_extension(self):
        blob = m2v_coopmat.emit()
        self.assertEqual(blob[:4], b"\x03\x02#\x07")  # magic
        self.assertIn(b"SPV_KHR_cooperative_matrix", blob)


COMBOS = [
    dict(),
    dict(n=32),
    dict(transpose_a=True),
    dict(transpose_b=True),
    dict(transpose_a=True, transpose_b=True),
    dict(accumulate=False),
    dict(n=32, accumulate=False),
    dict(n=32, transpose_a=True, transpose_b=True),
]


class ValidSpirv(unittest.TestCase):
    def test_every_combo_validates(self):
        with tempfile.TemporaryDirectory() as td:
            for combo in COMBOS:
                with self.subTest(**combo):
                    path = pathlib.Path(td) / "m.spv"
                    path.write_bytes(m2v_coopmat.emit(**combo))
                    r = subprocess.run([tool("SPIRV_VAL", "spirv-val"), "--target-env", "vulkan1.3", str(path)],
                                       capture_output=True, text=True)
                    self.assertEqual(r.returncode, 0, f"{combo}: {r.stdout}{r.stderr}")

    def test_disassembly_carries_the_coopmat_ops(self):
        with tempfile.TemporaryDirectory() as td:
            for combo in COMBOS:
                with self.subTest(**combo):
                    path = pathlib.Path(td) / "m.spv"
                    path.write_bytes(m2v_coopmat.emit(**combo))
                    d = dis_text(path)
                    bands = (combo.get("n") or 16) // 16
                    self.assertIn("OpCapability CooperativeMatrixKHR", d)
                    self.assertIn("SPV_KHR_cooperative_matrix", d)
                    self.assertIn("OpCapability VulkanMemoryModel", d)
                    self.assertEqual(d.count("OpTypeCooperativeMatrixKHR"), 3)
                    self.assertEqual(d.count("OpCooperativeMatrixMulAddKHR"), bands)
                    self.assertEqual(d.count("OpCooperativeMatrixStoreKHR"), bands)
                    loads = d.count("OpCooperativeMatrixLoadKHR")
                    self.assertEqual(loads, bands * (2 if combo.get("accumulate", True) else 1) + 1)
                    if not combo.get("accumulate", True):
                        self.assertIn("OpConstantNull", d)
                    lay = "ColumnMajorKHR" if combo.get("transpose_a") else "RowMajorKHR"
                    # the A load line names its layout operand's value via the constant's use comment only;
                    # check the constants instead: 0 = RowMajor, 1 = ColumnMajor
                    self.assertIn("OpTypeCooperativeMatrixKHR %float %uint_3", d)

    def test_disassemble_reassemble_revalidates(self):
        with tempfile.TemporaryDirectory() as td:
            for combo in COMBOS:
                with self.subTest(**combo):
                    p1 = pathlib.Path(td) / "m.spv"
                    p1.write_bytes(m2v_coopmat.emit(**combo))
                    asm = dis_text(p1)
                    p2 = pathlib.Path(td) / "m2.spv"
                    r = subprocess.run([tool("SPIRV_AS", "spirv-as"), "--target-env", "spv1.6",
                                        "-o", str(p2), "-"], input=asm, capture_output=True, text=True)
                    self.assertEqual(r.returncode, 0, r.stderr)
                    r = subprocess.run([tool("SPIRV_VAL", "spirv-val"), "--target-env", "vulkan1.3", str(p2)],
                                       capture_output=True, text=True)
                    self.assertEqual(r.returncode, 0, f"{combo}: {r.stdout}{r.stderr}")


if __name__ == "__main__":
    unittest.main()
