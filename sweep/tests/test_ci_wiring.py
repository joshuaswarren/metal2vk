"""Every tracked test file is run by some workflow.

Five test files under bench/ passed on a developer's machine for months and ran in no workflow.
A test file counts as run when a Python or pytest command in a workflow names it, discovers it
(`unittest discover -s DIR -p PATTERN`) or hands a directory above it to pytest. A command that
only collects, that filters with -k, or that ignores the file does not count. Needs git; skipped
in a tree without it."""
import fnmatch
import re
import shlex
import subprocess
import unittest
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
RUNNERS = ("python", "python3", "pytest")
SEPARATORS = ("&&", "||", ";", "|", "--")
NO_RUN = ("--collect-only", "--co", "--setup-only", "--setup-plan")
IGNORES = ("--ignore", "--ignore-glob", "--deselect")


def commands(text):
    """Each Python or pytest command of a workflow: its words, starting at the interpreter."""
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            words = shlex.split(line, comments=True)
        except ValueError:  # an unbalanced quote: a YAML scalar, not a shell line
            continue
        command = []
        for word in words + [";"]:
            if word not in SEPARATORS:
                command.append(word)
                continue
            # `run:` and a list dash come from the YAML; VAR=value words are the command's environment
            while command and (command[0] in ("-", "run:") or re.fullmatch(r"\w+=.*", command[0])):
                command.pop(0)
            if command and PurePosixPath(command[0]).name in RUNNERS:
                yield command
            command = []


def options(words, short, long):
    """The values of an option given as `-s V`, `--long V` or `--long=V`."""
    values = [words[i + 1] for i, word in enumerate(words[:-1]) if word in (short, long)]
    return values + [word.split("=", 1)[1] for word in words if word.startswith(long + "=")]


def covered(test, text):
    """True when the workflow text runs the test file `test` (a path relative to the repository)."""
    test = PurePosixPath(test)
    for words in commands(text):
        if "-k" in words or any(word in NO_RUN for word in words):
            continue  # a filtered or collect-only command proves nothing about one file
        ignored = [value for flag in IGNORES for value in options(words, flag, flag)]
        if any(fnmatch.fnmatch(str(test), value) or PurePosixPath(value) in (test, *test.parents) for value in ignored):
            continue
        if str(test) in words[1:]:
            return True
        if "discover" in words:
            start = PurePosixPath((options(words, "-s", "--start-directory") or ["."])[-1])
            pattern = (options(words, "-p", "--pattern") or ["test*.py"])[-1]
            if test.parent == start and fnmatch.fnmatch(test.name, pattern):
                return True
        elif "pytest" in [PurePosixPath(words[0]).name, *words[1:]]:
            for word in words[1:]:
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
        self.assertTrue(covered("a/test_x.py", "          FAST=1 .venv/bin/python a/test_x.py\n"))
        self.assertFalse(covered("a/test_x.py", "  run: python3 a/test_y.py\n"))

    def test_only_a_python_or_pytest_command_runs_a_file(self):
        self.assertFalse(covered("a/test_x.py", "  run: echo python3 a/test_x.py\n"))
        self.assertFalse(covered("a/test_x.py", "  run: cat a/test_x.py\n"))
        self.assertTrue(covered("a/test_x.py", "  run: cd . && python3 a/test_x.py\n"))
        self.assertTrue(covered("a/test_x.py", "  run: node cli record --out parts/ -- python -m pytest -q a\n"))

    def test_discover_covers_its_directory_and_pattern_only(self):
        step = "        run: python3 -m unittest discover -s a/b -p 'test_x*.py' -v\n"
        self.assertTrue(covered("a/b/test_x1.py", step))
        self.assertFalse(covered("a/b/test_y.py", step))
        self.assertFalse(covered("a/test_x1.py", step))
        self.assertFalse(covered("a/b/c/test_x1.py", step))

    def test_discover_takes_the_long_options_and_unittests_default_pattern(self):
        self.assertTrue(covered("a/test_x.py", "run: python3 -m unittest discover -s a\n"))
        self.assertTrue(covered("a/test_x.py", "run: python3 -m unittest discover --start-directory a --pattern 'test_x.py'\n"))
        self.assertTrue(covered("a/test_x.py", "run: python3 -m unittest discover --start-directory=a --pattern=test_x.py\n"))
        self.assertFalse(covered("a/test_x.py", "run: python3 -m unittest discover --start-directory=b\n"))

    def test_pytest_covers_everything_below_its_directory(self):
        step = "        run: .venv/bin/python -m pytest -q tools/tests\n"
        self.assertTrue(covered("tools/tests/test_x.py", step))
        self.assertTrue(covered("tools/tests/deep/test_x.py", step))
        self.assertFalse(covered("tools/other/test_x.py", step))
        self.assertTrue(covered("tools/tests/test_x.py", "run: pytest -q tools/tests\n"))

    def test_a_command_that_collects_filters_or_ignores_runs_nothing(self):
        for step in ("run: pytest -q --collect-only tools/tests\n",
                     "run: pytest -q --ignore=tools/tests/test_x.py tools/tests\n",
                     "run: pytest -q --ignore tools/tests tools\n",
                     "run: pytest -q --ignore-glob='tools/tests/test_*.py' tools/tests\n",
                     "run: pytest -q --deselect tools/tests/test_x.py tools/tests\n",
                     "run: pytest -q -k fast tools/tests\n",
                     "run: python3 -m unittest discover -s tools/tests -k fast\n"):
            self.assertFalse(covered("tools/tests/test_x.py", step), step)
        self.assertTrue(covered("tools/tests/test_x.py", "run: pytest -q --ignore=tools/tests/test_y.py tools/tests\n"))

    def test_a_comment_runs_nothing(self):
        self.assertFalse(covered("a/test_x.py", "  # python3 -m unittest discover -s a -p test_x.py\n"))
        self.assertFalse(covered("a/test_x.py", "  run: true  # python3 a/test_x.py\n"))

    def test_a_step_name_or_a_path_filter_runs_nothing(self):
        self.assertFalse(covered("a/test_x.py", "      - name: the tests of a (python3 a/test_x.py)\n"))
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
