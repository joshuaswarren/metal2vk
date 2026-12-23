#!/usr/bin/env python3
"""convolution2d -> SPV_KHR_cooperative_matrix lowering checks.

Every emitted 1x1 f32 module must be spirv-val clean (Vulkan 1.3), and its spirv-dis text must
carry the cooperative-matrix instructions, capability and extension. spirv-as round-trips each
disassembly. Tool paths: SPIRV_VAL / SPIRV_DIS / SPIRV_AS, else PATH.

Compiler-side evidence only: a clean spirv-val says the lowering emits valid cooperative-matrix
SPIR-V, not that a device runs it. A validator that does not know capability 6022
(CooperativeMatrixKHR) skips rather than failing the suite; Debian 12's spirv-tools 2023.1 is
that validator. CI should point SPIRV_VAL at a build that accepts the extension.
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
import m2v_conv2d


def tool(env, name):
    p = os.environ.get(env) or shutil.which(name)
    if not p:
        raise unittest.SkipTest(f"{name} not found (set {env} or add it to PATH)")
    return p


class Emit(unittest.TestCase):
    def test_rejects_unsupported_channel_counts(self):
        for bad in ({"cin": 8}, {"cout": 8}, {"cin": 64}, {"cout": 48}):
            with self.subTest(**bad):
                with self.assertRaises(ValueError):
                    m2v_conv2d.emit(**bad)

    def test_header_and_extension(self):
        blob = m2v_conv2d.emit()
        self.assertEqual(blob[:4], b"\x03\x02#\x07")
        self.assertIn(b"SPV_KHR_cooperative_matrix", blob)


COMBOS = [
    {},
    {"cin": 32},
    {"cout": 32},
    {"cin": 32, "cout": 32},
    {"accumulate": False},
    {"cin": 32, "cout": 32, "accumulate": False},
]


class ValidSpirv(unittest.TestCase):
    def test_every_combo_validates_and_disassembles(self):
        val = tool("SPIRV_VAL", "spirv-val")
        dis = tool("SPIRV_DIS", "spirv-dis")
        asm = tool("SPIRV_AS", "spirv-as")
        with tempfile.TemporaryDirectory() as td:
            probe = pathlib.Path(td) / "probe.spv"
            probe.write_bytes(m2v_conv2d.emit())
            r = subprocess.run([val, "--target-env", "vulkan1.3", str(probe)],
                               capture_output=True, text=True, check=False)
            if r.returncode != 0 and "6022" in (r.stdout + r.stderr):
                self.skipTest(f"{val} does not know CooperativeMatrixKHR (capability 6022)")
            for combo in COMBOS:
                with self.subTest(**combo):
                    path = pathlib.Path(td) / "c.spv"
                    path.write_bytes(m2v_conv2d.emit(**combo))
                    r = subprocess.run([val, "--target-env", "vulkan1.3", str(path)],
                                       capture_output=True, text=True, check=False)
                    self.assertEqual(r.returncode, 0, f"{combo}: {r.stdout}{r.stderr}")
                    d = subprocess.run([dis, str(path)], capture_output=True, text=True, check=False)
                    self.assertEqual(d.returncode, 0, d.stderr)
                    text = d.stdout
                    k_bands = (combo.get("cin") or 16) // 16
                    n_bands = (combo.get("cout") or 16) // 16
                    self.assertEqual(text.count("OpCooperativeMatrixMulAddKHR"), k_bands * n_bands)
                    self.assertIn("OpTypeCooperativeMatrixKHR", text)
                    self.assertIn("OpCooperativeMatrixLoadKHR", text)
                    self.assertIn("OpCooperativeMatrixStoreKHR", text)
                    self.assertIn("CooperativeMatrixKHR", text)
                    self.assertIn("SPV_KHR_cooperative_matrix", text)
                    if combo.get("accumulate", True):
                        self.assertIn("OpCooperativeMatrixLoadKHR", text)
                    else:
                        self.assertIn("OpConstantNull", text)
                    rt = pathlib.Path(td) / "rt.spv"
                    a = subprocess.run([asm, "-o", str(rt), "-"], input=text,
                                       capture_output=True, text=True, check=False)
                    self.assertEqual(a.returncode, 0, a.stderr)
                    v = subprocess.run([val, "--target-env", "vulkan1.3", str(rt)],
                                       capture_output=True, text=True, check=False)
                    self.assertEqual(v.returncode, 0, v.stderr)


if __name__ == "__main__":
    unittest.main()
