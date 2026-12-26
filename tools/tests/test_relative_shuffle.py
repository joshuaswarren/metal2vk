"""LLVM/SPIR-V A/B for relative shuffles, plus actual execution on lavapipe.

The instruction-count case uses the captured Nemotron SwiGLU inference kernel.
The executable fixture also checks vector components and defined edge lanes,
and runs the same descending-delta reduction as the production kernel.
"""
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import test_coopmat_epilogue as harness
import test_m2v_run as runner
from test_subgroup_lanes import LLVM_IR

ROOT = Path(__file__).resolve().parents[2]
NEMOTRON = ROOT / "sweep/mlx-batch/vlmb/nemotron_small_row_swiglu.metal"
LOCAL_SIZE = 64
MASKED = 0xDEADBEEF
PROBE = """#include <metal_stdlib>
using namespace metal;
[[kernel]] void relative_probe(device uint* out [[buffer(0)]],
                                uint t [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint size [[threads_per_simdgroup]]) {
  const ushort delta = ushort(1 + (size >= 8));
  const float x = float(lane * 3 + 41);
  const float4 v = x + float4(100, 200, 300, 400);
  const float up = simd_shuffle_up(x, delta);
  const float down = simd_shuffle_down(x, ushort(1));
  const float4 v_up = simd_shuffle_up(v, ushort(2));
  const float4 v_down = simd_shuffle_down(v, ushort(3));
  float sum = x;
  for (uint d = size >> 1; d != 0u; d >>= 1) {
    sum += simd_shuffle_down(sum, ushort(d));
  }

  // All lanes take part in each shuffle. Observe only results defined by Metal
  // and SPIR-V, including only lane zero's complete reduction.
  device uint* row = out + 14u * t;
  row[0] = lane;
  row[1] = size;
  row[2] = delta;
  row[3] = lane >= delta ? as_type<uint>(up) : 0xDEADBEEFu;
  row[4] = lane + 1 < size ? as_type<uint>(down) : 0xDEADBEEFu;
  for (uint j = 0; j < 4; ++j) {
    row[5 + j] = lane >= 2 ? as_type<uint>(v_up[j]) : 0xDEADBEEFu;
    row[9 + j] = lane + 3 < size ? as_type<uint>(v_down[j]) : 0xDEADBEEFu;
  }
  row[13] = lane == 0 ? as_type<uint>(sum) : 0xDEADBEEFu;
}
"""


def compiler_env(native, *, e2e=False):
    tools = [("CLANG", "clang"), ("OPT", "opt")]
    if e2e:
        tools += [("CLSPV", "clspv"), ("SPIRV_VAL", "spirv-val"), ("SPIRV_DIS", "spirv-dis")]
    return {**os.environ, **{k: harness.tool(k, v) for k, v in tools},
            "M2V_DEFS": "-DM2V_NATIVE_RELATIVE_SHUFFLE" if native else ""}


def compile_spv(work, src, native):
    env = compiler_env(native, e2e=True)
    r = subprocess.run([sys.executable, str(ROOT / "tools/m2v-compile"), "--msl", str(src),
                        "--out", str(work / "out"), "--cache", str(work / "cache"), "--json", "--timeout", "180"],
                       env=env, capture_output=True, text=True, timeout=240, check=False)
    if r.returncode:
        raise AssertionError(r.stdout + r.stderr)
    module = json.loads(r.stdout.strip().splitlines()[-1])
    subprocess.run([env["SPIRV_VAL"], "--target-env", "vulkan1.3", module["spv"]], check=True, timeout=30)
    asm = subprocess.check_output([env["SPIRV_DIS"], "--no-color", module["spv"]], text=True, timeout=30)
    return module, asm


def opcodes(asm):
    return Counter(re.findall(r"^\s*(?:%\S+ = )?(Op\w+)\b", asm, re.MULTILINE))


def float_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


class RelativeShuffleTests(unittest.TestCase):
    def test_frontend_emits_scalar_and_vector_value_delta_calls(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            src = work / "relative.metal"
            src.write_text(PROBE)
            ir = {}
            for native in (False, True):
                ir[native] = subprocess.check_output(
                    [sys.executable, "-c", LLVM_IR, str(ROOT / "sweep"), str(src), str(work / str(native)), "relative_probe"],
                    env=compiler_env(native), text=True, timeout=120,
                )
        self.assertIn("@_Z17sub_group_shufflefj", ir[False])
        self.assertNotIn("@m2v_relative_shuffle_", ir[False])
        self.assertNotIn("@_Z17sub_group_shuffle", ir[True])
        for direction in ("up", "down"):
            for ty, tag in (("float", "f32"), ("<4 x float>", "f32x4")):
                self.assertRegex(ir[True], rf"call [^\n]*{ty} @m2v_relative_shuffle_{direction}_{tag}\([^\n]*, i32 ")

    def test_nemotron_swiglu_loses_absolute_index_arithmetic(self):
        # Copy just this case so m2v-compile doesn't hash the entire fixture corpus.
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            src = work / "src" / NEMOTRON.name
            src.parent.mkdir()
            src.write_bytes(NEMOTRON.read_bytes())
            _, portable = compile_spv(work, src, False)
            _, native = compile_spv(work, src, True)
        old, new = opcodes(portable), opcodes(native)
        absolute, down = "OpGroupNonUniformShuffle", "OpGroupNonUniformShuffleDown"
        self.assertGreater(old[absolute], 0)
        self.assertEqual(old[absolute], new[down])
        self.assertEqual((old[down], new[absolute]), (0, 0))
        self.assertIn("BuiltIn SubgroupSize", portable)
        self.assertNotIn("BuiltIn SubgroupSize", native)
        self.assertGreater(sum(old.values()), sum(new.values()))
        self.assertNotIn("OpCapability GroupNonUniformShuffleRelative", portable)
        self.assertIn("OpCapability GroupNonUniformShuffleRelative", native)
        print(f"Nemotron SwiGLU: {old[absolute]} absolute -> {new[down]} relative shuffle sites; "
              f"{sum(old.values())} -> {sum(new.values())} SPIR-V instructions", flush=True)

    def test_scalar_vector_moves_and_reduction_match_on_software_vulkan(self):
        harness.tool("CC", "cc")
        if not runner.LVP:
            if os.environ.get("M2V_REQUIRE_E2E"):
                self.fail("lavapipe is required (install mesa-vulkan-drivers)")
            self.skipTest("lavapipe ICD manifest not installed")
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            src = work / "src" / "relative.metal"
            src.parent.mkdir()
            src.write_text(PROBE)
            initial = work / "initial.bin"
            initial.write_bytes(b"\xa5" * (LOCAL_SIZE * 14 * 4))
            env = {**os.environ, "VK_ICD_FILENAMES": str(runner.LVP), "M2V_DEV": "0"}
            results = []
            for native in (False, True):
                module, asm = compile_spv(work, src, native)
                if native:
                    # One vec4 shuffle per direction, with the vector result
                    # type, not four scalar instructions selecting components.
                    f32 = re.search(r"(%\S+) = OpTypeFloat 32\b", asm)[1]
                    vec = re.search(rf"(%\S+) = OpTypeVector {re.escape(f32)} 4\b", asm)[1]
                    for direction in ("Up", "Down"):
                        self.assertEqual(asm.count(f"OpGroupNonUniformShuffle{direction} {vec} "), 1)
                if not results:
                    exe = runner.build(td)
                    self.assertIsNotNone(exe, "could not build m2v-run (install libvulkan-dev)")
                out = work / f"{native}.bin"
                r = subprocess.run([str(exe), module["spv"], module["name"], "1", "1", "1", "--local", str(LOCAL_SIZE), "1", "1",
                                    "--no-timestamps", "--buf", str(initial), "--dump", f"0:{out}"],
                                   env=env, text=True, capture_output=True, timeout=30, check=False)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                results.append(out.read_bytes())
        self.assertEqual(*results)
        self.assertEqual(len(results[0]), LOCAL_SIZE * 14 * 4)
        for lane, size, delta, *got in struct.iter_unpack("<14I", results[0]):
            self.assertIn(size, (4, 8, 16, 32, 64))
            self.assertLess(lane, size)
            self.assertEqual(delta, 1 + (size >= 8))

            def value(source, bias=0, *, width=size):
                return float_bits(source * 3 + 41 + bias) if 0 <= source < width else MASKED

            expected = [value(lane - delta), value(lane + 1)]
            expected.extend(value(lane - 2, 100 * j) for j in range(1, 5))
            expected.extend(value(lane + 3, 100 * j) for j in range(1, 5))
            expected.append(float_bits(size * 41 + 3 * size * (size - 1) // 2) if lane == 0 else MASKED)
            self.assertEqual(got, expected, (lane, size))


if __name__ == "__main__":
    unittest.main()
