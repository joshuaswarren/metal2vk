"""No clang, no clspv: the failure rows sweep/m2v_sweep.compile_entry hands
tools/m2v-compile are driven through main() with the toolchain pointed at
/bin/true and compile_entry patched out.

A parse FAIL only fills row["features"] when clang's message matches one of
feature_keys' patterns; a missing include or a syntax error leaves the list
empty. The front door used to index row["features"][0] before checking the
select:/refused: prefixes, so the commonest compile failure crashed with
IndexError instead of writing <cache>/logs/<key>.log and exiting 4.
"""
import importlib.machinery
import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
CLI = REPO / "tools" / "m2v-compile"
TRUE = shutil.which("true") or "/bin/true"


def load_cli():
    loader = importlib.machinery.SourceFileLoader("m2v_compile", str(CLI))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def fail_row(error, features):
    return {"set": "tf", "file": "k.metal", "entry": "(none)", "variant": "-",
            "parse": "FAIL", "ir": "", "spv": "", "val": "", "error": error,
            "detail": "clang: " + error, "features": features, "kernel": "",
            "args": []}


class FailureRowTests(unittest.TestCase):
    def run_cli(self, row):
        mod = load_cli()
        sweep = mod.m2v_sweep
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            msl = td / "k.metal"
            msl.write_text("kernel void k() {}\n")
            out, cache = td / "out", td / "cache"
            with mock.patch.multiple(sweep, CLANG=TRUE, OPT=TRUE,
                                     CLSPV=TRUE, SPIRV_VAL=TRUE), \
                    mock.patch.object(sweep, "compile_entry",
                                      return_value=(row, {})):
                with self.assertRaises(SystemExit) as cm:
                    mod.main(["--msl", str(msl), "--out", str(out),
                              "--cache", str(cache)])
            return cm.exception.code, cache

    def test_empty_features_fail_is_a_logged_compile_error(self):
        # feature_keys maps only 3 clang spellings; "file not found" leaves []
        code, cache = self.run_cli(fail_row(
            "fatal error: 'metal_stdlib' file not found", []))
        self.assertEqual(code, 4)
        self.assertTrue(list((cache / "logs").glob("*.log")))

    def test_select_fail_still_exits_usage(self):
        code, _cache = self.run_cli(fail_row(
            "no entry named 'missing'", ["select: no entry named 'missing'"]))
        self.assertEqual(code, 2)

    def test_refused_row_still_exits_3(self):
        row = fail_row("", ["refused:tensor ops"])
        row["parse"] = "refused"
        code, _cache = self.run_cli(row)
        self.assertEqual(code, 3)


if __name__ == "__main__":
    unittest.main()
