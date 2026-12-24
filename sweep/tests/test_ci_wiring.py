"""Every tracked test file is run by some workflow.

Five test files under bench/ passed on a developer's machine for months and ran in no workflow.
A test file counts as run when a workflow command names it, discovers it (`unittest discover -s DIR
-p PATTERN`) or hands a directory above it to pytest. Needs git; skipped in a tree without it."""
import fnmatch
import shlex
import subprocess
import unittest
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"


def commands(text):
    """The words of each workflow line that is not a comment."""
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            yield shlex.split(line, comments=True)
        except ValueError:  # an unbalanced quote: a YAML scalar, not a shell line
            yield line.split()


def covered(test, text):
    """True when the workflow text runs the test file `test` (a path relative to the repository)."""
    test = PurePosixPath(test)
    for words in commands(text):
        if str(test) in words:
            runners = [PurePosixPath(word).name for word in words[:words.index(str(test))]]
            if any(name in ("python", "python3", "pytest") for name in runners):
                return True
        if "discover" in words:
            options = words[words.index("discover") + 1:]
            value = {"-s": ".", "-p": "test*.py"}
            for flag, argument in zip(options, options[1:]):
                if flag in value:
                    value[flag] = argument
            start = PurePosixPath(value["-s"])
            if test.parent == start and fnmatch.fnmatch(test.name, value["-p"]):
                return True
        if "pytest" in words:
            for word in words[words.index("pytest") + 1:]:
                if not word.startswith("-") and PurePosixPath(word) in test.parents:
                    return True
    return False


def tracked_tests():
    listing = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "--", "test_*.py", "*/test_*.py"],
                             capture_output=True, text=True, check=False)
    if listing.returncode != 0:
        return None
    return sorted(path for path in listing.stdout.split("\0") if path)


class CoveredTests(unittest.TestCase):
    def test_a_named_file_is_covered(self):
        self.assertTrue(covered("a/test_x.py", "  run: python3 a/test_x.py --fast\n"))
        self.assertFalse(covered("a/test_x.py", "  run: python3 a/test_y.py\n"))

    def test_discover_covers_its_directory_and_pattern_only(self):
        step = "        run: python3 -m unittest discover -s a/b -p 'test_x*.py' -v\n"
        self.assertTrue(covered("a/b/test_x1.py", step))
        self.assertFalse(covered("a/b/test_y.py", step))
        self.assertFalse(covered("a/test_x1.py", step))
        self.assertFalse(covered("a/b/c/test_x1.py", step))

    def test_discover_without_a_pattern_takes_unittests_default(self):
        self.assertTrue(covered("a/test_x.py", "run: python3 -m unittest discover -s a\n"))

    def test_pytest_covers_everything_below_its_directory(self):
        step = "        run: .venv/bin/python -m pytest -q tools/tests\n"
        self.assertTrue(covered("tools/tests/test_x.py", step))
        self.assertTrue(covered("tools/tests/deep/test_x.py", step))
        self.assertFalse(covered("tools/other/test_x.py", step))

    def test_a_comment_runs_nothing(self):
        self.assertFalse(covered("a/test_x.py", "  # python3 -m unittest discover -s a -p test_x.py\n"))
        self.assertFalse(covered("a/test_x.py", "  run: true  # python3 a/test_x.py\n"))

    def test_a_step_name_runs_nothing(self):
        self.assertFalse(covered("a/test_x.py", "      - name: the tests of a (test_x.py)\n"))

    def test_a_path_filter_runs_nothing(self):
        self.assertFalse(covered("a/test_x.py", "      - a/test_x.py\n"))


class WorkflowTests(unittest.TestCase):
    def test_every_tracked_test_file_is_run_by_a_workflow(self):
        tests = tracked_tests()
        if tests is None:
            self.skipTest("not a git checkout")
        self.assertIn("sweep/tests/test_ci_wiring.py", tests)
        text = "\n".join(path.read_text() for path in sorted(WORKFLOWS.glob("*.yml")))
        missing = [test for test in tests if not covered(test, text)]
        self.assertEqual(missing, [], "no workflow runs these test files: " + ", ".join(missing))


if __name__ == "__main__":
    unittest.main()
