"""census.py over a fixture kernel dir (needs clang with a spir64 target)."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CENSUS = ROOT / "census.py"


def run_census(kdir):
    return subprocess.run([sys.executable, str(CENSUS), str(ROOT), str(kdir)],
                          capture_output=True, text=True, timeout=120)


class Census(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if shutil.which("clang") is None:
            raise unittest.SkipTest("clang not installed")
        if shutil.which("glslc") is None:
            raise unittest.SkipTest("glslc not installed")
        r = subprocess.run(
            ["clang", "--target=spir64", "-x", "cl", "-cl-std=clc++2021",
             "-cl-ext=-__opencl_c_generic_address_space", "-fsyntax-only", "-"],
            input="", capture_output=True, text=True)
        if r.returncode != 0:
            raise unittest.SkipTest("clang too old for the clc++2021/spir64 flags")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.k = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_clean_and_broken_kernels_bucket_separately(self):
        (self.k / "ok.metal").write_text("kernel void k() {}\n")
        (self.k / "sub").mkdir()
        (self.k / "sub" / "bad.metal").write_text("kernel void broken( {\n")
        r = run_census(self.k)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("files=2 parse_ok=1", r.stdout)
        self.assertRegex(r.stdout, r"ok\.metal\s+OK")
        self.assertRegex(r.stdout, r"sub/bad\.metal\s+FAIL\(\d+\)")
        self.assertIn("error buckets", r.stdout)

    def test_a_clean_dir_reports_all_ok(self):
        (self.k / "a.metal").write_text("kernel void a() {}\n")
        (self.k / "b.metal").write_text("kernel void b(int x) { int y = x; }\n")
        r = run_census(self.k)
        self.assertIn("files=2 parse_ok=2", r.stdout)
        self.assertNotIn("FAIL", r.stdout)

    def test_an_empty_dir_reports_zero(self):
        r = run_census(self.k)
        self.assertIn("files=0 parse_ok=0", r.stdout)


if __name__ == "__main__":
    unittest.main()
