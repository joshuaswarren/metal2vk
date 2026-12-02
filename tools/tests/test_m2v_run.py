"""m2v-run argument and module checks: typed exits, never a crash or an out-of-range dispatch.

Builds m2v-run.c with cc. Set M2V_VK_INCLUDE to a Vulkan-Headers include directory when the system headers
predate VK_KHR_cooperative_matrix. The device test runs on lavapipe when its ICD manifest is installed.
"""
import json
import os
from pathlib import Path
import resource
import shutil
import struct
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
LVP = next(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"), None) if Path("/usr/share/vulkan/icd.d").is_dir() else None
HEADER_ONLY = struct.pack("<5I", 0x07230203, 0x00010000, 0, 1, 0)  # a module with no instructions
HUGE_BOUND = struct.pack("<5I", 0x07230203, 0x00010000, 0, 0xFFFFFFFF, 0)


def build(td):
    exe = Path(td) / "m2v-run"
    inc = ["-I", os.environ["M2V_VK_INCLUDE"]] if os.environ.get("M2V_VK_INCLUDE") else []
    r = subprocess.run(["cc", "-O2", *inc, str(REPO / "m2v-run.c"), "-lvulkan", "-o", str(exe)], capture_output=True, text=True)
    return exe if r.returncode == 0 else None


class M2vRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.exe = build(cls.td.name) if shutil.which("cc") else None
        if not cls.exe:
            raise unittest.SkipTest("m2v-run.c does not build here (set M2V_VK_INCLUDE)")

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def run_exe(self, *args, stdin=None, env=None, limit_as=1 << 30):
        pre = lambda: resource.setrlimit(resource.RLIMIT_AS, (limit_as, limit_as))
        r = subprocess.run([str(self.exe), *map(str, args)], input=stdin, capture_output=True, timeout=20,
                           env={**os.environ, **(env or {})}, preexec_fn=pre)
        last = r.stdout.decode().strip().splitlines()[-1:] or [""]
        return r.returncode, json.loads(last[0]) if last[0].startswith("{") else None, r.stderr.decode()

    def file(self, name, data):
        p = Path(self.td.name) / name
        p.write_bytes(data)
        return p

    def test_negative_grid_is_a_usage_error(self):
        rc, js, err = self.run_exe(self.file("h.spv", HEADER_ONLY), "main", -1, 1, 1)
        self.assertEqual(rc, 1, err)
        self.assertEqual(js["status"], "error")

    def test_negative_local_size_is_a_usage_error(self):
        rc, js, err = self.run_exe(self.file("h.spv", HEADER_ONLY), "main", 1, 1, 1, "--local", -64, 1, 1)
        self.assertEqual(rc, 1, err)

    def test_iters_beyond_int_range_is_a_usage_error(self):
        rc, js, err = self.run_exe(self.file("h.spv", HEADER_ONLY), "main", 1, 1, 1, "--iters", 2**32 + 1)
        self.assertEqual(rc, 1, err)

    def test_dump_index_is_checked_in_full(self):
        # 16 digits: a check on a truncated copy of the index would read "000000000000000", then dump buffer 5
        buf = self.file("b.bin", b"\0" * 16)
        rc, js, err = self.run_exe(self.file("h.spv", HEADER_ONLY), "main", 1, 1, 1, "--buf", buf,
                                   "--dump", "0000000000000005:" + str(Path(self.td.name) / "out.bin"))
        self.assertEqual(rc, 1, err)
        self.assertIn("--dump", js["detail"])

    def test_huge_id_bound_is_not_allocated(self):
        rc, js, err = self.run_exe(self.file("big.spv", HUGE_BOUND), "main", 1, 1, 1)
        self.assertEqual(rc, 8, err)
        self.assertIn("no entry point", js["detail"])

    def test_module_from_a_pipe(self):
        rc, js, err = self.run_exe("/dev/stdin", "main", 1, 1, 1, stdin=HEADER_ONLY)
        self.assertEqual(rc, 8, err)
        self.assertIn("no entry point", js["detail"])

    @unittest.skipUnless(LVP and shutil.which("spirv-as"), "needs lavapipe and spirv-as")
    def test_variable_pointers_reports_both_features(self):
        asm = """OpCapability Shader
OpCapability VariablePointersStorageBuffer
OpCapability VariablePointers
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%main = OpFunction %void None %fn
%l = OpLabel
OpReturn
OpFunctionEnd
"""
        src = self.file("vp.spvasm", asm.encode())
        spv = Path(self.td.name) / "vp.spv"
        subprocess.run(["spirv-as", "--target-env", "vulkan1.1", str(src), "-o", str(spv)], check=True)
        rc, js, err = self.run_exe(spv, "main", 1, 1, 1, "--no-timestamps", env={"VK_ICD_FILENAMES": str(LVP), "M2V_DEV": "0"},
                                   limit_as=16 << 30)
        if rc == 5 and "variablePointers" in js["detail"]:
            self.skipTest("lavapipe lacks variable pointers")
        self.assertEqual(rc, 0, err)
        self.assertEqual(sorted(js["required_features"]), ["variablePointers", "variablePointersStorageBuffer"])


if __name__ == "__main__":
    unittest.main()
