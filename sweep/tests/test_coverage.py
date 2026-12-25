"""Exercise the coverage gate CLI without a compiler, GPU, or third-party packages."""
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


GATE = Path(__file__).resolve().parents[1] / "check_coverage.py"
WORKFLOW = GATE.parents[1] / ".github/workflows/sweep.yml"


def row(entry, *, variant="-", parse="ok", spv="ok", val="ok", error=""):
    return {"set": "uzu", "file": "kernel.metal", "entry": entry,
            "variant": variant, "parse": parse, "spv": spv, "val": val, "error": error}


class CoverageGateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.floor = self.directory / "floor.txt"

    def run_gate(self, rows, floor, *, update=False):
        result = self.directory / "result.json"
        result.write_text(json.dumps(rows))
        self.floor.write_text("".join(entry + "\n" for entry in floor))
        command = [sys.executable, str(GATE), str(result), "--floor", str(self.floor)]
        if update:
            command.append("--update")
        return subprocess.run(command, capture_output=True, text=True, timeout=5, check=False)

    def test_empty_sweep_fails_without_rewriting_the_floor(self):
        floor = ["uzu/kernel.metal::kept[-]"]
        for update in (False, True):
            with self.subTest(update=update):
                result = self.run_gate([], floor, update=update)
                self.assertEqual(result.returncode, 1)
                self.assertIn("no sweep entries", result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(self.floor.read_text().splitlines(), floor)

    def test_all_failed_rows_cannot_erase_the_floor_on_update(self):
        floor = ["uzu/kernel.metal::kept[-]"]
        result = self.run_gate([row("kept", val="FAIL", error="invalid module")], floor, update=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("no valid sweep entries", result.stderr)
        self.assertEqual(self.floor.read_text().splitlines(), floor)

    def test_only_floor_entries_must_be_valid(self):
        floor = ["uzu/kernel.metal::kept[-]"]
        result = self.run_gate([row("kept"), row("new", val="FAIL", error="invalid module")], floor)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.floor.read_text().splitlines(), floor)

    def test_update_rewrites_the_floor_with_valid_entries_sorted(self):
        result = self.run_gate([
            row("zeta"), row("alpha"), row("gone", val="FAIL", error="invalid module"),
        ], ["uzu/kernel.metal::gone[-]", "uzu/kernel.metal::stale[-]"], update=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.floor.read_text().splitlines(),
                         ["uzu/kernel.metal::alpha[-]", "uzu/kernel.metal::zeta[-]"])

    def test_a_lost_entry_with_no_error_field_is_a_regression(self):
        floor = ["uzu/kernel.metal::kept[-]"]
        r = row("kept", spv="FAIL", val="")
        del r["error"]
        result = self.run_gate([r], floor)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(floor[0], result.stdout)

    def test_a_timeout_without_the_clspv_note_is_a_regression(self):
        floor = ["uzu/kernel.metal::broken[-]"]
        result = self.run_gate([
            row("broken", spv="FAIL", val="", error="timeout after 300 s"),
        ], floor)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(floor[0], result.stdout)

    def test_missing_floor_entry_fails(self):
        missing = "uzu/kernel.metal::missing[-]"
        result = self.run_gate([row("other")], [missing])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(missing, result.stdout)
        self.assertEqual(self.floor.read_text().splitlines(), [missing])

    def test_invalid_floor_entry_fails(self):
        failed = "uzu/kernel.metal::kept[-]"
        result = self.run_gate([row("kept", val="FAIL", error="invalid module")], [failed])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(failed, result.stdout)

    def test_valid_variant_does_not_cover_a_missing_variant(self):
        missing = "uzu/kernel.metal::kept[half]"
        result = self.run_gate([row("kept", variant="float")], [missing])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(missing, result.stdout)

    def test_clspv_timeout_warns_without_lowering_floor(self):
        floor = ["uzu/kernel.metal::slow[-]"]
        for error in ("timeout", "timeout after 300 s (clspv does not finish)"):
            with self.subTest(error=error):
                result = self.run_gate([row("slow", spv="FAIL", val="", error=error)], floor)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(floor[0], result.stdout)
                self.assertEqual(self.floor.read_text().splitlines(), floor)

    def test_timeout_does_not_hide_a_separate_regression(self):
        floor = ["uzu/kernel.metal::slow[-]", "uzu/kernel.metal::broken[-]"]
        result = self.run_gate([
            row("slow", spv="FAIL", val="", error="timeout after 300 s (clspv does not finish)"),
            row("broken", val="FAIL", error="invalid module"),
        ], floor)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(floor[1], result.stdout)

    def test_timeout_identifier_in_parse_error_is_a_regression(self):
        floor = ["uzu/kernel.metal::broken[-]"]
        result = self.run_gate([
            row("broken", parse="FAIL", spv="", val="", error="use of undeclared identifier 'timeout'"),
        ], floor)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(floor[0], result.stdout)

    def test_clspv_error_starting_with_timeout_is_a_regression(self):
        floor = ["uzu/kernel.metal::broken[-]"]
        result = self.run_gate([
            row("broken", spv="FAIL", val="", error="timeout option is invalid"),
        ], floor)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(floor[0], result.stdout)

    def test_the_ci_step_fails_when_an_entry_is_lost(self):
        # The step once piped the gate into tee without pipefail: 69 lost entries passed for two months.
        step = re.search(r"- name: Coverage gate\n        run: \|\n((?: {10}.*\n)+)", WORKFLOW.read_text())
        self.assertIsNotNone(step, "sweep.yml has no 'Coverage gate' step with a run block")
        (self.directory / "sweep").mkdir()
        (self.directory / "out").mkdir()
        shutil.copy(GATE, self.directory / "sweep")
        (self.directory / "sweep/coverage-floor.txt").write_text("uzu/kernel.metal::kept[-]\n")
        for val, expected in (("ok", 0), ("FAIL", 1)):
            (self.directory / "out/ci.json").write_text(json.dumps([row("kept", val=val, error="redefinition of 'X'")]))
            # GitHub runs a step without a shell of its own as `bash -e`
            result = subprocess.run(["bash", "-e", "-c", step.group(1)], cwd=self.directory,
                                    capture_output=True, text=True, timeout=30, check=False)
            self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

    def test_new_valid_entries_are_reported_without_failing(self):
        result = self.run_gate([row("kept"), row("fresh")], ["uzu/kernel.metal::kept[-]"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("1 entries are valid now and not in the floor", result.stdout)
        self.assertIn("run with --update", result.stdout)
        self.assertEqual(self.floor.read_text().splitlines(), ["uzu/kernel.metal::kept[-]"])

    def test_a_row_without_a_variant_reads_as_the_bare_entry(self):
        # every writer stamps variant ("-" when the entry has none); a hand-made row without
        # the field must not crash the gate with a KeyError traceback
        result = self.run_gate([{"set": "uzu", "file": "kernel.metal", "entry": "kept",
                                 "parse": "ok", "spv": "ok", "val": "ok", "error": ""}],
                               ["uzu/kernel.metal::kept[-]"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertIn("1 of 1 entries", result.stdout)

    def test_update_replaces_floor_with_sorted_valid_entries(self):
        result = self.run_gate([
            row("zeta"), row("broken", val="FAIL", error="invalid module"), row("alpha"),
        ], ["uzu/kernel.metal::old[-]"], update=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.floor.read_text(), "uzu/kernel.metal::alpha[-]\nuzu/kernel.metal::zeta[-]\n")


if __name__ == "__main__":
    unittest.main()
