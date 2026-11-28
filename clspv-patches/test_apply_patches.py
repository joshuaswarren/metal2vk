"""Apply-script contracts: fail closed on a missing tree, patch + stay idempotent."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
APPLIES = sorted(HERE.glob("apply-*.py"))


class FailClosed(unittest.TestCase):
    def test_every_script_refuses_an_empty_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            for script in APPLIES:
                with self.subTest(script=script.name):
                    r = subprocess.run([sys.executable, str(script), tmp],
                                       capture_output=True, text=True, timeout=30)
                    self.assertNotEqual(r.returncode, 0, f"{script.name} patched nothing and reported success")


class Marker(unittest.TestCase):
    COMPILER = (
        "// clspv source\n"
        "static llvm::cl::opt<bool> cl_single_precision_constants(\n"
        "    \"single-precision-constants\", llvm::cl::init(false));\n"
    )

    def root(self, tmp):
        lib = Path(tmp) / "lib"
        lib.mkdir(parents=True)
        (lib / "Compiler.cpp").write_text(self.COMPILER)
        return tmp

    def test_patch_then_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.root(tmp)
            script = HERE / "apply-m2v-marker.py"
            r = subprocess.run([sys.executable, str(script), root],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("marker added", r.stdout)
            body = (Path(root) / "lib" / "Compiler.cpp").read_text()
            self.assertIn("m2v_spec_constants", body)
            self.assertIn("m2v-spec-constants", body)
            self.assertIn("cl_single_precision_constants", body)  # anchor kept
            r = subprocess.run([sys.executable, str(script), root],
                               capture_output=True, text=True)
            self.assertIn("already present", r.stdout)
            self.assertEqual((Path(root) / "lib" / "Compiler.cpp").read_text(), body)

    def test_missing_anchor_fails_closed_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "lib"
            lib.mkdir(parents=True)
            target = lib / "Compiler.cpp"
            target.write_text("// no anchor here\n")
            r = subprocess.run([sys.executable, str(HERE / "apply-m2v-marker.py"), tmp],
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertEqual(target.read_text(), "// no anchor here\n")


if __name__ == "__main__":
    unittest.main()
