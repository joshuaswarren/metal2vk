"""Read forwarding respects workgroup phase, address and visibility boundaries."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sweep"))
from spv_workgroup_reads import fold  # noqa: E402

BARRIER = "OpControlBarrier %two %two %acqrel"
FIXTURE = f'''OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %tile %other %output
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %arr ArrayStride 4
OpMemberDecorate %block 0 Offset 0
OpDecorate %block Block
OpDecorate %output DescriptorSet 0
OpDecorate %output Binding 0
%void = OpTypeVoid
%uint = OpTypeInt 32 0
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%acqrel = OpConstant %uint 264
%arr = OpTypeArray %uint %two
%block = OpTypeStruct %uint
%wg_tile = OpTypePointer Workgroup %arr
%wg_uint = OpTypePointer Workgroup %uint
%out_block = OpTypePointer StorageBuffer %block
%out_uint = OpTypePointer StorageBuffer %uint
%fn = OpTypeFunction %void
%tile = OpVariable %wg_tile Workgroup
%other = OpVariable %wg_tile Workgroup
%output = OpVariable %out_block StorageBuffer
%main = OpFunction %void None %fn
%entry = OpLabel
%p = OpAccessChain %wg_uint %tile %zero
OpStore %p %one
{BARRIER}
%a = OpLoad %uint %p
{BARRIER}
%q = OpAccessChain %wg_uint %tile %zero
%b = OpLoad %uint %q
{BARRIER}
%sum = OpIAdd %uint %a %b
%dst = OpAccessChain %out_uint %output %zero
OpStore %dst %sum
OpReturn
OpFunctionEnd
'''


@unittest.skipUnless(all(shutil.which(x) for x in ("spirv-as", "spirv-val", "spirv-dis")),
                     "requires SPIRV-Tools")
class TestWorkgroupReads(unittest.TestCase):
    def _rewrite(self, source):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            asm, before, after = (root / n for n in ("fixture.spvasm", "before.spv", "after.spv"))
            asm.write_text(source, encoding="utf-8")
            subprocess.run(["spirv-as", "--target-env", "vulkan1.3", asm, "-o", before], check=True,
                           capture_output=True, text=True)
            raw = before.read_bytes()
            candidate, loads, chains = fold(raw)
            after.write_bytes(candidate)
            for module in (before, after):
                subprocess.run(["spirv-val", "--target-env", "vulkan1.3", module], check=True,
                               capture_output=True, text=True)
            self.assertEqual(fold(candidate), (candidate, 0, 0))
            return raw, candidate, loads, chains, subprocess.check_output(["spirv-dis", after], text=True)

    def test_forwards_read_and_drops_duplicate_chain_only(self):
        _, _, loads, chains, text = self._rewrite(FIXTURE)
        self.assertEqual((loads, chains), (1, 1))
        self.assertEqual(text.count("OpControlBarrier"), 3)
        self.assertEqual(text.count("OpLoad"), 1)
        self.assertEqual(text.count("OpStore"), 2)

    def test_disjoint_workgroup_store_does_not_invalidate(self):
        source = FIXTURE.replace("%b = OpLoad", "%r = OpAccessChain %wg_uint %other %zero\n"
                                 "OpStore %r %one\n%b = OpLoad")
        self.assertEqual(self._rewrite(source)[2:4], (1, 1))

    def test_any_store_to_the_same_allocation_invalidates(self):
        for marker in ("%a = OpLoad %uint %p", "%b = OpLoad %uint %q"):
            with self.subTest(marker=marker):
                source = FIXTURE.replace(marker, marker + "\n%r = OpAccessChain %wg_uint %tile %one\nOpStore %r %one")
                self.assertEqual(self._rewrite(source)[2:4], (0, 0))

    def test_requires_full_bracketing_workgroup_fences(self):
        source = FIXTURE.replace(f"{BARRIER}\n%sum", "%sum")
        weak = FIXTURE.replace(f"{BARRIER}\n%q", "OpControlBarrier %two %two %zero\n%q")
        for case in (source, weak):
            self.assertEqual(self._rewrite(case)[2:4], (0, 0))

    def test_preserves_volatile_or_escaped_pointer_access(self):
        volatile = FIXTURE.replace("%b = OpLoad %uint %q", "%b = OpLoad %uint %q Volatile")
        escape = FIXTURE.replace("%b = OpLoad %uint %q", "%alias = OpCopyObject %wg_uint %q\n"
                                "%b = OpLoad %uint %alias")
        different = FIXTURE.replace("%q = OpAccessChain %wg_uint %tile %zero",
                                    "%q = OpAccessChain %wg_uint %tile %one")
        for case in (volatile, escape, different):
            raw, candidate, loads, chains, _ = self._rewrite(case)
            self.assertEqual((loads, chains), (0, 0))
            self.assertEqual(raw, candidate)

    def test_preserves_read_with_an_untracked_result_use(self):
        source = FIXTURE.replace("%sum = OpIAdd %uint %a %b",
                                 "%pop = OpBitCount %uint %b\n%sum = OpIAdd %uint %pop %b")
        raw, candidate, loads, chains, _ = self._rewrite(source)
        self.assertEqual((loads, chains), (0, 0))
        self.assertEqual(raw, candidate)

    def test_unknown_call_does_not_join_phases(self):
        source = FIXTURE.replace("%q =", "%call = OpFunctionCall %void %helper\n%q =")
        source += "%helper = OpFunction %void None %fn\n%helper_block = OpLabel\nOpReturn\nOpFunctionEnd\n"
        self.assertEqual(self._rewrite(source)[2:4], (0, 0))


if __name__ == "__main__":
    unittest.main()
