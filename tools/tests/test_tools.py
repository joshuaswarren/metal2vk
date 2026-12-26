import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def run(script, *args, cwd=None):
    return subprocess.run([sys.executable, str(ROOT / script), *map(str, args)],
                          capture_output=True, text=True, cwd=cwd, timeout=60)


class ParseUzuMetrics(unittest.TestCase):
    def page(self, entries):
        """The payload sits escaped in the page; the parser unescapes \\" to " first."""
        return "".join(json.dumps(e, separators=(",", ":")).replace('"', '\\"') for e in entries)

    def entry(self, model="qwen3", part="macos-m1-pool", dev="macos-m1-pool",
              out_toks=55.55, in_toks=1234.56, mem=4.5 * 2**30, src="checkpoint-x"):
        return {"key": "k", "participant_key": part, "role": "r", "engine": "uzu",
                "version": "1", "model": {"name": model},
                "benchmarks": {dev: {"summary": {"output": {"autoregressive": out_toks},
                                               "input": in_toks, "memory": mem},
                                     "source": src}}}

    def test_rows_for_the_named_device_sorted_and_formatted(self):
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "page.html"
            entries = [self.entry("b-model"), self.entry("a-model"),
                       self.entry("c-model", dev="other-device")]  # different device key: skipped
            page.write_text(self.page(entries))
            r = run("parse-uzu-metrics.py", page, "macos-m1-pool")
            self.assertEqual(r.returncode, 0, r.stderr)
            lines = r.stdout.strip().splitlines()
            self.assertTrue(lines[0].startswith("macos-m1-pool: output tok/s"))
            self.assertEqual(len(lines), 3)  # header + two matching rows
            self.assertIn("a-model", lines[1])
            self.assertIn("b-model", lines[2])
            self.assertIn("out=   55.5", lines[1])
            self.assertIn("in=  1234.6", lines[1])
            self.assertIn("mem=   4.5", lines[1])
            self.assertIn("checkpoint-x", lines[1])

    def test_missing_device_and_unparseable_rows_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "page.html"
            e = self.entry("m")
            e["benchmarks"] = {}          # no summary for the device
            broken = '{"key":"k","participant_key":"p","role":"r","engine":"uzu","version":"1",{unclosed'
            page.write_text(self.page([e]) + broken)
            r = run("parse-uzu-metrics.py", page, "macos-m1-pool")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.strip().splitlines(), ["macos-m1-pool: output tok/s (autoregressive), input tok/s, resident GiB, checkpoint"])


class HostApiSurvey(unittest.TestCase):
    def test_counts_metal_types_methods_and_objc_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            metal = Path(tmp) / "crates/uzu-engine/src/backends/metal"
            metal.mkdir(parents=True)
            (metal / "a.rs").write_text(
                "let d: MTLDevice = x.new_compute_pipeline_state_with_function(f);\n"
                "enc.dispatch_threadgroups(a, b);\n"
                "let s = metal::MTLSize::default();\n"
                "objc2::runtime::Bool x; msg_send![o, retain];\n")
            (metal / "b.rs").write_text("enc.end_encoding();\nbuf.contents();\n")
            r = run("host-api-survey.py", tmp)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("files=2", r.stdout)
            self.assertIn("('MTLDevice', 1)", r.stdout)
            self.assertIn("('new_compute_pipeline_state_with_function', 1)", r.stdout)
            self.assertIn("('end_encoding', 1)", r.stdout)
            self.assertIn("('contents', 1)", r.stdout)
            self.assertIn("objc2::runtime::Bool", r.stdout)


class GenShimExtras(unittest.TestCase):
    def test_the_committed_headers_match_what_the_generator_emits_today(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "gen-shim-extras.py"
            shutil.copy(ROOT / "gen-shim-extras.py", script)
            (Path(tmp) / "include").mkdir()  # the generator writes under include/ beside itself

            r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                               cwd=tmp, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual((Path(tmp) / "include/m2v_vec_ctors.h").read_bytes(),
                             (ROOT / "include/m2v_vec_ctors.h").read_bytes())

    def test_every_type_and_width_macro_is_emitted(self):
        header = (ROOT / "include/m2v_vec_ctors.h").read_text()
        for t in ("char", "uchar", "short", "ushort", "int", "uint", "long", "ulong", "float", "half"):
            for w in (2, 3, 4, 8, 16):
                self.assertIn(f"#define {t}{w}(...) m2v::mk<{t}{w}>(__VA_ARGS__)", header)


class CompileScript(unittest.TestCase):
    def test_the_printed_result_is_the_validators(self):
        for rc in (0, 1):
            with self.subTest(rc=rc), tempfile.TemporaryDirectory() as tmp:
                stub = 'while [ $# -gt 1 ]; do [ "$1" = -o ] && echo x > "$2"; shift; done\n'
                # clspv must emit a real binary: the peephole pass reads it before
                # spirv-val. This is an empty Vulkan compute shader, with no folds.
                words = (
                    0x07230203, 0x00010000, 0, 5, 0,       # SPIR-V 1.0 header
                    0x00020011, 1,                          # OpCapability Shader
                    0x0003000E, 0, 1,                       # OpMemoryModel Logical GLSL450
                    0x0004000F, 5, 3, 0x6B,                # OpEntryPoint GLCompute %3 "k"
                    0x00060010, 3, 17, 1, 1, 1,            # OpExecutionMode %3 LocalSize
                    0x00020013, 1,                          # %1 = OpTypeVoid
                    0x00030021, 2, 1,                       # %2 = OpTypeFunction %1
                    0x00050036, 1, 3, 0, 2,                # %3 = OpFunction %1 None %2
                    0x000200F8, 4,                          # %4 = OpLabel
                    0x000100FD, 0x00010038,                 # OpReturn; OpFunctionEnd
                )
                spv = Path(tmp) / "shader.spv"
                spv.write_bytes(struct.pack(f"<{len(words)}I", *words))
                clspv = 'while [ $# -gt 1 ]; do [ "$1" = -o ] && cat "$TEST_SPIRV" > "$2"; shift; done\n'
                for name, body in (("clang", stub), ("opt", stub), ("clspv", clspv), ("spirv-val", f"exit {rc}\n")):
                    tool = Path(tmp) / name
                    tool.write_text("#!/bin/bash\n" + body)
                    tool.chmod(0o755)
                env = {"PATH": f"{tmp}:/usr/bin:/bin", "HOME": tmp, "UZU_ROOT": tmp,
                       "CLSPV": f"{tmp}/clspv", "TEST_SPIRV": str(spv)}
                r = subprocess.run(["bash", str(ROOT / "compile.sh"), f"{tmp}/out", "softmax"], env=env,
                                   capture_output=True, text=True, timeout=60)
                self.assertIn(f"spirv-val rc={rc} ", r.stdout, r.stderr)


class FrontDoorFingerprint(unittest.TestCase):
    def test_a_named_pipe_beside_the_kernel_does_not_block(self):
        # m2v-compile hashes the two directories above a kernel; for /tmp/x/k.metal that is all of /tmp, pipes included
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "k.h").write_text("x")
            os.mkfifo(Path(tmp) / "pipe")
            code = f"import runpy; print(runpy.run_path({str(ROOT / 'tools/m2v-compile')!r})['tree_hash']({tmp!r}))"
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
