#!/usr/bin/env python3
"""tools/tests/run.py run_sibling: a compile that dies before its JSON result
line must be reported as a failed check, not kill the whole 32-kernel parity
table with an IndexError (empty stdout), a JSONDecodeError (stdout that ends
in a traceback), or a FileNotFoundError (the sweep produced no sweep.json)."""

import importlib.util
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent

spec = importlib.util.spec_from_file_location("m2v_selfcheck_run", HERE / "run.py")
run_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_mod)


class TestResultLine(unittest.TestCase):
    def test_parses_last_json_line(self):
        line = run_mod.result_line('{"status": "ok", "name": "k"}\n', "")
        self.assertEqual(line["status"], "ok")

    def test_empty_stdout_is_error_not_indexerror(self):
        line = run_mod.result_line("", "clang: boom\n")
        self.assertEqual(line["status"], "error")
        self.assertIn("boom", line["detail"])

    def test_non_json_stdout_is_error_not_decodeerror(self):
        line = run_mod.result_line("Traceback (most recent call last):\nsegfault\n", "")
        self.assertEqual(line["status"], "error")

    def test_silent_crash_names_no_output(self):
        line = run_mod.result_line("", "")
        self.assertEqual(line["status"], "error")
        self.assertEqual(line["detail"], "no output")


class TestSiblingCrashedCompile(unittest.TestCase):
    def test_crash_is_a_failed_check_not_a_suite_abort(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            metal = root / "zig" / "kernels" / "metal" / "sibling"
            metal.mkdir(parents=True)
            for i in range(32):
                (metal / f"k{i:02d}.metal").write_text("kernel void k() {}\n")
            # a stand-in m2v-compile that dies with nothing on stdout
            crash = root / "crash-compile"
            crash.write_text("import sys\nsys.stderr.write('driver crash\\n')\nsys.exit(1)\n")
            run_mod.CLI = crash
            fails_before = run_mod.fails
            run_mod.run_sibling(root)  # must return, not raise
        self.assertGreater(run_mod.fails, fails_before)


if __name__ == "__main__":
    unittest.main()
