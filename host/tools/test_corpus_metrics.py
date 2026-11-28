import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent


def run(script, *args, cwd=None):
    return subprocess.run([sys.executable, str(script), *map(str, args)],
                          capture_output=True, text=True, cwd=cwd)


class ParseUzuMetrics(unittest.TestCase):
    S = REPO / "parse-uzu-metrics.py"

    def page(self, rows):
        body = "".join(json.dumps(r, separators=(",", ":")) for r in rows)
        d = Path(tempfile.mkdtemp())
        p = d / "page.html"
        p.write_text(f"<html>{body}</html>")
        return p

    def row(self, name, **kw):
        return {"key": name, "participant_key": "dev", "role": "r",
                "engine": "e", "version": "1",
                "model": {"name": name},
                "benchmarks": {"dev": {"summary": {
                    "output": {"autoregressive": kw.get("out", 42.5)},
                    "input": kw.get("inp", 100.2),
                    "memory": kw.get("mem", 2 * 2**30)},
                    "source": kw.get("src", "ckpt")}}}

    def test_extracts_matching_device(self):
        p = self.page([self.row("k1", out=42.5),
                       self.row("k2"),
                       {"key": "other-dev-row", "participant_key": "x", "role": "",
                        "engine": "e", "version": "1", "model": {"name": "other"},
                        "benchmarks": {"not-dev": {"summary": {}, "source": "x"}}}])
        r = run(self.S, p, "dev")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("k1", r.stdout)
        self.assertIn("k2", r.stdout)
        self.assertIn("out=   42.5", r.stdout)
        self.assertIn("mem=   2.0", r.stdout)
        self.assertNotIn("other-dev-row", r.stdout)

    def test_escaped_quotes_normalized(self):
        d = Path(tempfile.mkdtemp())
        p = d / "page.html"
        p.write_text('x{\\"key\\":\\"k1\\",\\"participant_key\\":\\"dev\\",'
                     '\\"role\\":\\"\\",\\"engine\\":\\"e\\",\\"version\\":\\"1\\",'
                     '\\"model\\":{\\"name\\":\\"k1\\"},'
                     '\\"benchmarks\\":{\\"dev\\":{\\"summary\\":{\\"output\\":'
                     '{\\"autoregressive\\":9.9}},\\"source\\":\\"c\\"}}}y')
        r = run(self.S, p, "dev")
        self.assertIn("k1", r.stdout)
        self.assertIn("out=    9.9", r.stdout)


class RsqrtCorpus(unittest.TestCase):
    S = REPO / "m2v_rsqrt_corpus.py"

    def test_write_check_padded(self):
        d = Path(tempfile.mkdtemp()) / "corpus"
        r = run(self.S, "write", d)
        self.assertEqual(r.returncode, 0, r.stderr)
        for f in ("inputs.u32le.bin", "manifest.json", "corpus.sha256"):
            self.assertTrue((d / f).exists(), f)
        r = run(self.S, "check", d)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        padded = d / "pad.bin"
        r = run(self.S, "padded", d, padded)
        self.assertEqual(r.returncode, 0, r.stderr)
        data = padded.read_bytes()
        words = len(data) // 4
        self.assertEqual(words % 64, 0)  # pads to a 64-word boundary
        tail = struct.unpack("<I", data[-4:])[0]
        self.assertEqual(tail, 0x3F800000)  # 1.0f padding

    def test_tamper_fails_check(self):
        d = Path(tempfile.mkdtemp()) / "corpus"
        run(self.S, "write", d)
        b = bytearray((d / "inputs.u32le.bin").read_bytes())
        b[0] ^= 0xFF
        (d / "inputs.u32le.bin").write_bytes(bytes(b))
        r = run(self.S, "check", d)
        self.assertNotEqual(r.returncode, 0)


class SavePublished(unittest.TestCase):
    def test_writes_three_devices(self):
        d = Path(tempfile.mkdtemp()) / "proj" / "sub"
        d.mkdir(parents=True)
        shutil.copy(REPO / "save-published.py", d / "save-published.py")
        shutil.copy(REPO / "parse-uzu-metrics.py", d / "parse-uzu-metrics.py")
        page = d / "page.html"
        page.write_text('{"key":"k1","participant_key":"macos-m1-pool",'
                        '"role":"","engine":"e","version":"1"}')
        r = run(d / "save-published.py", page)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = d.parent.parent / "docs" / "omarchy-linux" / "data"
        for dev in ("macos-m1-pool", "macos-m2-pool", "macos-m5-max-pool"):
            self.assertTrue((out / f"uzu-published-{dev}.txt").exists(), dev)


class DiffResults(unittest.TestCase):
    S = REPO / "sweep" / "diff_results.py"

    def test_added_dropped_changed(self):
        d = Path(tempfile.mkdtemp())
        a = [{"set": "s", "file": "f", "entry": "k1", "variant": "-", "val": "ok"},
             {"set": "s", "file": "f", "entry": "k2", "variant": "-", "val": "ok"}]
        b = [{"set": "s", "file": "f", "entry": "k1", "variant": "-", "val": "FAIL"},
             {"set": "s", "file": "f", "entry": "k3", "variant": "-", "val": "ok"}]
        (d / "a.json").write_text(json.dumps(a))
        (d / "b.json").write_text(json.dumps(b))
        r = run(self.S, d / "a.json", d / "b.json")
        self.assertIn("base 2 rows, after 2 rows", r.stdout)
        self.assertIn("DROPPED:", r.stdout)
        self.assertIn("k2", r.stdout)
        self.assertIn("ADDED:", r.stdout)
        self.assertIn("k3", r.stdout)
        self.assertIn("k1", r.stdout)


class MakeSpecs(unittest.TestCase):
    def test_regenerates_committed_specs(self):
        d = Path(tempfile.mkdtemp()) / "vlmb"
        d.mkdir()
        shutil.copy(REPO / "sweep" / "mlx-batch" / "vlmb" / "make_specs.py",
                    d / "make_specs.py")
        r = run(d / "make_specs.py")
        self.assertEqual(r.returncode, 0, r.stderr)
        committed = REPO / "sweep" / "mlx-batch" / "vlmb" / "specs"
        gen = d / "specs"
        committed_names = {p.name for p in committed.iterdir()}
        gen_names = {p.name for p in gen.iterdir()}
        # every generated spec must match its committed twin byte for byte
        for n in gen_names:
            self.assertEqual((gen / n).read_text(), (committed / n).read_text(), n)
        # known drift: wkv7_kernel.json is committed but the generator does
        # not emit it (added by hand, or the generator lost the call site).
        self.assertEqual(committed_names - gen_names, {"wkv7_kernel.json"})
        self.assertFalse(gen_names - committed_names)


class ScopedStatusGate(unittest.TestCase):
    def test_self_check_ok(self):
        r = run(REPO / "m2v_rsqrt_scoped_status_check.py")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("scoped status check: ok", r.stdout)
        self.assertIn("miss pass unsupported", r.stdout)
        self.assertIn("match fail pass", r.stdout)


class ReflectFixture(unittest.TestCase):
    def test_fixture_module(self):
        spv = REPO / "host" / "m2v-host" / "tests" / "fixtures" / "vary_add.spv"
        r = run(REPO / "m2v-reflect.py", spv)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        self.assertEqual(out["module"], str(spv))
        self.assertIn("Shader", out["capabilities"])
        self.assertIsInstance(out["kernels"], list)


if __name__ == "__main__":
    unittest.main()
