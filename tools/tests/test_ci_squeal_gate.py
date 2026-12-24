"""No GPU, no Squeal: the exit code tools/ci/ci_squeal_gate.py gives a `squeal run --json` report.

The pull-request pytest job skips the classic `pytest tools/tests` when this gate exits 0, so 0 has to mean
that the files Squeal ran vouch for the whole diff. A report where they do not (nothing selected, a changed
path that selects no test file, a code from Squeal other than 0) must send the job to the classic suite
instead, which is exit 3.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

GATE = Path(__file__).resolve().parents[2] / "tools" / "ci" / "ci_squeal_gate.py"


def files(*verdicts):
    return [{"path": f"tools/tests/test_{i}.py", "verdict": verdict} for i, verdict in enumerate(verdicts)]


# Three reports the pinned Squeal 0.1.812 wrote for this repository on a machine with no clang, cut to the
# fields a reader needs. Each stands for a pull request that changes the files in "changedPaths".
ONLY_A_TEST_FILE = {
    "changedPaths": ["tools/tests/test_signbit.py"], "code": 0, "unmatched": [], "wholeGroup": False,
    "selected": [{"from": "run", "initialState": "queued", "path": "tools/tests/test_signbit.py",
                  "project": "tools-tests", "verdict": "passed"}],
    "verdict": {"code": 0, "line": "Selected test files of group pytest completed at revision 0: no known "
                                   "failures; 1 test file, 1 queued by this request"}}
A_TEST_FILE_AND_THE_SHIM = {
    "changedPaths": ["include/metal_stdlib", "tools/tests/test_signbit.py"], "code": 3,
    "unmatched": ["include/metal_stdlib"], "wholeGroup": False,
    "selected": [{"from": "store", "initialState": "current", "path": "tools/tests/test_signbit.py",
                  "project": "tools-tests", "verdict": "passed"}],
    "verdict": {"code": 3, "line": "Selected test files of group pytest have no verdict: include/metal_stdlib "
                                   "selects no test file of any group"}}
ONLY_THE_SHIM = {"changedPaths": ["include/metal_stdlib"], "code": 3, "unmatched": ["include/metal_stdlib"],
                 "wholeGroup": False, "selected": [], "verdict": None}


class SquealGateTests(unittest.TestCase):
    def gate(self, report, argv=None):
        """(exit code, stdout, stderr) of the gate on ``report``: an object to dump as JSON, or raw text."""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "squeal-run.json"
            path.write_text(report if isinstance(report, str) else json.dumps(report), encoding="utf-8")
            result = subprocess.run([sys.executable, str(GATE), *([str(path)] if argv is None else argv)],
                                    capture_output=True, text=True, timeout=30)
        return result.returncode, result.stdout, result.stderr

    def test_files_that_ran_and_passed_let_the_classic_suite_be_skipped(self):
        code, out, _ = self.gate({"selected": files("passed", "passed"), "code": 0})
        self.assertEqual(code, 0)
        self.assertIn("2 selected test file(s) passed", out)

    def test_one_file_that_passed_is_enough_beside_skipped_ones_and_the_count_says_so(self):
        code, out, _ = self.gate({"selected": files("skipped", "passed", "skipped"), "code": 0})
        self.assertEqual(code, 0)
        self.assertIn("1 of 3 selected test file(s) passed", out)

    def test_a_selection_where_every_file_was_skipped_falls_back(self):
        # a verdict Squeal did not give in the three runs above (a file of skipped tests came back "passed");
        # should it give it, no test ran and a clean code proves nothing
        for selected in (files("skipped"), files("skipped", "skipped", "skipped")):
            code, out, err = self.gate({"selected": selected, "code": 0})
            self.assertEqual(code, 3, selected)
            self.assertIn("every selected test file was skipped", err)
            self.assertNotIn("passed", out)

    def test_a_changed_path_that_selects_no_test_file_falls_back_though_the_file_that_ran_passed(self):
        # the shim header is compiled by every shim test and imported by none, so Squeal maps it to no test file
        code, out, err = self.gate(A_TEST_FILE_AND_THE_SHIM)
        self.assertEqual(code, 3)
        self.assertIn("select no test file: include/metal_stdlib", err)
        self.assertEqual(out, "")
        # the list alone decides, whatever code comes with it
        self.assertEqual(self.gate({"selected": files("passed"), "code": 0, "unmatched": ["compile.sh"]})[0], 3)
        self.assertEqual(self.gate({"selected": files("passed"), "code": 0, "unmatched": "compile.sh"})[0], 3)
        self.assertEqual(self.gate(ONLY_THE_SHIM)[0], 3)

    def test_a_code_from_squeal_other_than_0_falls_back_though_every_selected_file_passed(self):
        for squeal_code in (3, 1, 2, None, "0"):
            code, out, err = self.gate({"selected": files("passed", "passed"), "code": squeal_code, "unmatched": []})
            self.assertEqual(code, 3, squeal_code)
            self.assertIn("squeal's own code", err)
            self.assertEqual(out, "")
        self.assertEqual(self.gate({"selected": files("passed")})[0], 3)  # no code at all

    def test_a_file_whose_every_test_was_skipped_is_passed_to_squeal_and_so_to_the_gate(self):
        """Not what one would want, and written down so that nobody takes exit 0 for more than it is: the
        five tests of test_signbit.py were all skipped in this run, and Squeal's verdict for the file is
        "passed". The report has no test counts, so the gate cannot tell."""
        self.assertEqual(self.gate(ONLY_A_TEST_FILE)[0], 0)

    def test_an_empty_selection_falls_back_whatever_code_squeal_gave(self):
        for squeal_code in (0, 3):
            code, _, err = self.gate({"selected": [], "code": squeal_code})
            self.assertEqual(code, 3, squeal_code)
            self.assertIn("no test files selected", err)

    def test_a_failed_file_fails_the_job_with_no_fallback_and_is_named(self):
        code, _, err = self.gate({"selected": files("passed", "failed", "skipped"), "code": 1})
        self.assertEqual(code, 1)
        self.assertIn("FAIL tools/tests/test_1.py", err)
        self.assertNotIn("test_0.py", err)

    def test_a_failure_wins_over_a_file_with_no_verdict(self):
        self.assertEqual(self.gate({"selected": files("timeout", "failed"), "code": 1})[0], 1)

    def test_a_file_with_any_other_verdict_or_none_falls_back_and_is_named(self):
        for verdict in ("timeout", "unknown", "", None):
            code, _, err = self.gate({"selected": files("passed", verdict), "code": 0})
            self.assertEqual(code, 3, verdict)
            self.assertIn("tools/tests/test_1.py", err)

    def test_a_report_with_no_selected_block_passes_only_on_a_clean_code(self):
        self.assertEqual(self.gate({"code": 0})[0], 0)
        for squeal_code in (1, 2, 3, None, "0"):
            self.assertEqual(self.gate({"code": squeal_code})[0], 3, squeal_code)
        self.assertEqual(self.gate({})[0], 3)

    def test_a_report_that_cannot_be_read_as_one_falls_back(self):
        for report in ("not json", "", "[]", "3", '{"selected": "all", "code": 0}', '{"selected": ["x"], "code": 0}'):
            self.assertEqual(self.gate(report)[0], 3, report)
        # an entry that is not an object is not passed over because a file beside it passed
        self.assertEqual(self.gate({"selected": [*files("passed"), "tools/tests/test_1.py"], "code": 0})[0], 3)

    def test_a_missing_file_or_wrong_arguments_fall_back(self):
        self.assertEqual(self.gate({}, argv=["/nonexistent/squeal-run.json"])[0], 3)
        self.assertEqual(self.gate({}, argv=[])[0], 3)
        self.assertEqual(self.gate({}, argv=["a.json", "b.json"])[0], 3)


if __name__ == "__main__":
    unittest.main()
