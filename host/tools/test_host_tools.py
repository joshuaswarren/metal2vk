import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
TOOLS = REPO / "host" / "tools"


def run(script, *args, cwd=None):
    return subprocess.run([sys.executable, str(script), *map(str, args)],
                          capture_output=True, text=True, cwd=cwd)


class KernelReport(unittest.TestCase):
    S = TOOLS / "kernel-report.py"

    def write(self, records):
        d = Path(tempfile.mkdtemp())
        p = d / "m2v-kernels.json"
        p.write_text("\n".join(json.dumps(r) for r in records) + "\n")
        return d, p

    def test_counts_and_top_reasons(self):
        recs = [
            {"run": 1, "source": "a.metal", "kernel": "k1", "translated": True, "diagnostic": ""},
            {"run": 1, "source": "a.metal", "kernel": "k2", "translated": False,
             "diagnostic": "error: use of undeclared identifier 'x' (in foo) | detail"},
            {"run": 1, "source": "b.metal", "kernel": "k3", "translated": False,
             "diagnostic": "error: use of undeclared identifier 'y' (in bar)"},
            {"run": 1, "source": "b.metal", "kernel": "k4", "translated": True, "diagnostic": ""},
        ]
        d, p = self.write(recs)
        r = run(self.S, p)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("2 translated / 2 failed / 4 total", r.stdout)
        self.assertIn("`use of undeclared identifier 'x'`", r.stdout)
        self.assertIn("`a.metal` | 1 | 1", r.stdout)
        self.assertIn("`b.metal` | 1 | 1", r.stdout)

    def test_newest_run_selected(self):
        recs = [
            {"run": 1, "source": "a", "kernel": "k1", "translated": False, "diagnostic": "x"},
            {"run": 2, "source": "a", "kernel": "k1", "translated": True, "diagnostic": ""},
        ]
        d, p = self.write(recs)
        r = run(self.S, p)
        self.assertIn("Run 2", r.stdout)
        self.assertIn("1 translated / 0 failed / 1 total", r.stdout)
        rfile = d / "run"
        rfile.write_text("1\n")
        r = run(self.S, p, rfile)
        self.assertIn("Run 1", r.stdout)
        self.assertIn("0 translated / 1 failed", r.stdout)

    def test_empty_file_fails(self):
        d, p = self.write([])
        p.write_text("")
        r = run(self.S, p)
        self.assertNotEqual(r.returncode, 0)


class MakeGate(unittest.TestCase):
    S = TOOLS / "make-gate.py"

    def test_states_and_weakest_wins(self):
        d = Path(tempfile.mkdtemp())
        rows = [
            {"val": "ok", "kernel": "k1", "ref": "ok", "file": "a", "entry": "k1"},
            {"val": "ok", "kernel": "k1", "ref": "FAIL mismatch", "file": "b", "entry": "k1"},
            {"val": "ok", "kernel": "k2", "ref": "ok", "file": "a", "entry": "k2"},
            {"val": "ok", "kernel": "k3", "ref": "noreference", "file": "a", "entry": "k3"},
            {"val": "bad", "kernel": "k4", "ref": "ok", "file": "a", "entry": "k4"},
        ]
        rp = d / "rows.json"
        rp.write_text(json.dumps(rows))
        fb = d / "fb.json"
        fb.write_text(json.dumps({"k3": {"cpu": "ref3"}}))
        out = d / "out.json"
        r = run(self.S, rp, out, "--fallbacks", fb, "--tag", "t1")
        self.assertEqual(r.returncode, 0, r.stderr)
        gate = json.loads(out.read_text())
        self.assertEqual(gate["kernels"]["k1"]["state"], "failed")  # failed < unverified < verified
        self.assertEqual(gate["kernels"]["k2"]["state"], "verified")
        self.assertIn("t1:", gate["kernels"]["k2"]["evidence"])
        self.assertEqual(gate["kernels"]["k3"]["state"], "unverified")
        self.assertNotIn("k4", gate["kernels"])  # val != ok is dropped
        self.assertEqual(gate["fallbacks"], {"k3": {"cpu": "ref3"}})
        self.assertIn("verified 1, unverified 1, failed 1", r.stdout)


class HostApiSurvey(unittest.TestCase):
    S = REPO / "host-api-survey.py"

    def test_counts(self):
        d = Path(tempfile.mkdtemp())
        m = d / "crates" / "uzu-engine" / "src" / "backends" / "metal"
        m.mkdir(parents=True)
        (m / "a.rs").write_text(
            "let d: MTLDevice = metal::Device::system();\n"
            "e.new_library_with_source();\n"
            "e.commit();\n"
            "let s: NSString = NSString::new();\n")
        r = run(self.S, d)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("files=1 rust_loc=4", r.stdout)
        self.assertIn("MTLDevice", r.stdout)
        self.assertIn("new_library_with_source", r.stdout)
        self.assertIn("NSString", r.stdout)


class GenShimExtras(unittest.TestCase):
    S = REPO / "gen-shim-extras.py"

    def test_generates_and_matches_committed(self):
        d = Path(tempfile.mkdtemp())
        shutil.copy(self.S, d / self.S.name)
        (d / "include").mkdir()
        r = run(d / self.S.name, cwd=d)
        self.assertEqual(r.returncode, 0, r.stderr)
        gen = (d / "include" / "m2v_vec_ctors.h").read_text()
        committed = (REPO / "include" / "m2v_vec_ctors.h").read_text()
        self.assertEqual(gen, committed)  # drift check: regenerate = committed
        for t in ("char", "uchar", "short", "ushort", "int", "uint",
                  "long", "ulong", "float", "half"):
            for w in (2, 3, 4, 8, 16):
                self.assertIn(f"#define {t}{w}(...)", gen)
        # the MPP header is written by hand: a stub from here would overwrite it
        self.assertEqual([p.name for p in (d / "include").iterdir()], ["m2v_vec_ctors.h"])


class MakeM2vlib(unittest.TestCase):
    S = TOOLS / "make-m2vlib.py"
    SPV = b"\x03\x02\x23\x07" + b"\x00" * 60

    def fixture(self, refl=None, gates=None, constants=None):
        d = Path(tempfile.mkdtemp())
        spv = d / "m.spv"
        spv.write_bytes(self.SPV)
        rp = d / "m.json"
        rp.write_text(json.dumps(refl if refl is not None else {
            "kernels": [{
                "name": "k1",
                "workgroup_size": [64, 1, 1],
                "args": [
                    {"ordinal": 0, "kind": "storage_buffer", "binding": 1, "set": 0},
                    {"ordinal": 1, "kind": "pod_push_constant", "offset": 16, "size": 8},
                    {"ordinal": 2, "kind": "workgroup_memory", "spec_id": 3},
                ]}],
            "push_constant_regions": {"block": {"offset": 0, "size": 16}},
        }))
        out = d / "out.m2vlib"
        extra = []
        if gates is not None:
            gp = d / "gates.json"
            gp.write_text(json.dumps(gates))
            extra += ["--gates", gp]
        if constants is not None:
            cp = d / "const.json"
            cp.write_text(json.dumps(constants))
            extra += ["--constants", cp]
        return d, spv, rp, out, extra

    def unpack(self, out):
        blob = out.read_bytes()
        self.assertEqual(blob[:4], b"M2VL")
        ver, jlen = struct.unpack("<II", blob[4:12])
        self.assertEqual(ver, 1)
        desc = json.loads(blob[12:12 + jlen])
        spv_at = blob[12 + jlen:]
        pad = (len(spv_at) - len(self.SPV))
        self.assertEqual(spv_at[pad:], self.SPV)
        self.assertEqual((12 + jlen + pad) % 4, 0)  # spv offset is 4-aligned
        return desc

    def test_layout_and_descriptor(self):
        d, spv, rp, out, extra = self.fixture()
        r = run(self.S, spv, rp, out, *extra)
        self.assertEqual(r.returncode, 0, r.stderr)
        fn = self.unpack(out)["functions"][0]
        self.assertEqual(fn["name"], "k1")
        self.assertEqual(fn["workgroup_size"], [64, 1, 1])
        self.assertEqual(fn["buffers"], [{"arg": 0, "binding": 1, "set": 0}])
        self.assertEqual(fn["push"]["size"], 24)  # pod end 24 > region end 16
        self.assertEqual(fn["push"]["words"], [{"arg": 1, "offset": 16, "size": 8}])
        self.assertEqual(fn["threadgroup"], [{"arg": 2, "spec_id": 3}])
        self.assertEqual(fn["gate"]["state"], "unverified")

    def test_gate_rules(self):
        d, spv, rp, out, extra = self.fixture(
            gates={"k1": {"state": "verified", "evidence": "t1"}})
        r = run(self.S, spv, rp, out, *extra)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.unpack(out)["functions"][0]["gate"]["state"], "verified")
        for bad in ({"k1": {"state": "running"}},
                    {"k1": {"state": "verified"}}):
            d, spv, rp, out, extra = self.fixture(gates=bad)
            r = run(self.S, spv, rp, out, *extra)
            self.assertNotEqual(r.returncode, 0)

    def test_constants_and_coopmat(self):
        d, spv, rp, out, extra = self.fixture(
            constants={"k1": [{"index": 0, "spec_id": 7, "type": "uint"}]})
        r = run(self.S, spv, rp, out, "--uses-coopmat", *extra)
        self.assertEqual(r.returncode, 0, r.stderr)
        fn = self.unpack(out)["functions"][0]
        self.assertEqual(fn["constants"], [{"index": 0, "spec_id": 7, "type": "uint"}])
        self.assertTrue(fn["uses_coopmat"])


class Census(unittest.TestCase):
    S = REPO / "census.py"

    def test_ok_and_fail_rows(self):
        d = Path(tempfile.mkdtemp())
        k = d / "kernels"
        k.mkdir()
        (k / "good.metal").write_text("kernel void good() {}\n")
        (k / "bad.metal").write_text("kernel void bad() { undeclared_xyz += 1; }\n")
        r = run(self.S, d, k)
        self.assertIn("files=2", r.stdout)
        self.assertIn("FAIL", r.stdout)
        self.assertIn("good.metal", r.stdout)
        self.assertIn("bad.metal", r.stdout)


if __name__ == "__main__":
    unittest.main()
