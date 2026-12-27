"""Exact SPIR-V structural and soundness tests for subgroup atomic coalescing."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "sweep")]
from spv_subgroup_atomic_coalesce import fold  # noqa: E402
from spv_subgroup_atomic_coalesce_abba import (  # noqa: E402
    assembly_storage_loop,
    assembly_workgroup_divergent,
    function_ops,
)


@unittest.skipUnless(all(shutil.which(x) for x in ("spirv-as", "spirv-val", "spirv-dis")),
                     "requires SPIRV-Tools")
class TestSubgroupAtomicCoalesce(unittest.TestCase):
    def _rewrite(self, source: str):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asm, before, after = (root / n for n in ("fixture.spvasm", "before.spv", "after.spv"))
            asm.write_text(source, encoding="utf-8")
            subprocess.run(["spirv-as", "--target-env", "vulkan1.3", asm, "-o", before],
                           check=True, capture_output=True, text=True)
            raw = before.read_bytes()
            rewritten, count = fold(raw)
            after.write_bytes(rewritten)
            for path in (before, after):
                subprocess.run(["spirv-val", "--target-env", "vulkan1.3", path],
                               check=True, capture_output=True, text=True)
            self.assertEqual(fold(rewritten), (rewritten, 0))
            return raw, rewritten, count, subprocess.check_output(["spirv-dis", after], text=True)

    def test_coalesces_uniform_storage_buffer_loop_atomic(self):
        _, after, count, text = self._rewrite(assembly_storage_loop())
        self.assertEqual(count, 1)
        b = function_ops(after)
        self.assertEqual((b["atomic_adds"], b["sg_reduces"], b["sg_elects"]), (1, 1, 1))
        self.assertIn("OpGroupNonUniformIAdd", text)
        self.assertIn("OpGroupNonUniformElect", text)

    def test_coalesces_divergent_workgroup_atomic(self):
        _, after, count, _ = self._rewrite(assembly_workgroup_divergent())
        self.assertEqual(count, 1)
        b = function_ops(after)
        self.assertEqual((b["atomic_adds"], b["sg_reduces"], b["sg_elects"]), (1, 1, 1))

    def test_coalesces_bitwise_and_minmax_atomics_and_remaps_phi(self):
        src = """OpCapability Shader
OpCapability GroupNonUniform
OpCapability GroupNonUniformArithmetic
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %wg %acc_or %acc_max %inb %out
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %wg BuiltIn WorkgroupId
OpDecorate %words ArrayStride 4
OpMemberDecorate %buf 0 Offset 0
OpDecorate %buf Block
OpDecorate %inb DescriptorSet 0
OpDecorate %inb Binding 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 1
%void = OpTypeVoid
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%v3 = OpTypeVector %uint 3
%words = OpTypeRuntimeArray %uint
%buf = OpTypeStruct %words
%bp = OpTypePointer StorageBuffer %buf
%wp = OpTypePointer StorageBuffer %uint
%wgp = OpTypePointer Workgroup %uint
%cp = OpTypePointer Input %v3
%fn = OpTypeFunction %void
%gid = OpVariable %cp Input
%wg = OpVariable %cp Input
%acc_or = OpVariable %wgp Workgroup
%acc_max = OpVariable %wgp Workgroup
%inb = OpVariable %bp StorageBuffer
%out = OpVariable %bp StorageBuffer
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%wgscope = OpConstant %uint 2
%main = OpFunction %void None %fn
%entry = OpLabel
%g3 = OpLoad %v3 %gid
%idx = OpCompositeExtract %uint %g3 0
%src = OpAccessChain %wp %inb %c0 %idx
%v = OpLoad %uint %src
%p = OpINotEqual %bool %v %c0
OpSelectionMerge %merge None
OpBranchConditional %p %then %merge
%then = OpLabel
%u1 = OpAtomicOr %uint %acc_or %wgscope %c0 %v
%u2 = OpAtomicUMax %uint %acc_max %wgscope %c0 %v
OpBranch %merge
%merge = OpLabel
%phi = OpPhi %uint %c0 %entry %c1 %then
%dst = OpAccessChain %wp %out %c0 %idx
OpStore %dst %phi
OpReturn
OpFunctionEnd
"""
        _, _, count, text = self._rewrite(src)
        self.assertEqual(count, 2)
        self.assertIn("OpGroupNonUniformBitwiseOr", text)
        self.assertIn("OpGroupNonUniformUMax", text)

    def test_refuses_lane_dependent_pointer(self):
        # Indexing output by GlobalInvocationId is lane-dependent, not subgroup-uniform.
        src = assembly_storage_loop().replace(
            "%dst = OpAccessChain %wp %out %c0 %w",
            "%dst = OpAccessChain %wp %out %c0 %idx",
        )
        before, after, count, _ = self._rewrite(src)
        self.assertEqual(count, 0)
        self.assertEqual(before, after)

    def test_refuses_used_atomic_result(self):
        src = assembly_storage_loop().replace(
            "%unused = OpAtomicIAdd %uint %dst %dev %c0 %val\nOpBranch %latch",
            "%unused = OpAtomicIAdd %uint %dst %dev %c0 %val\n%keep = OpIAdd %uint %unused %c1\nOpBranch %latch",
        )
        before, after, count, _ = self._rewrite(src)
        self.assertEqual(count, 0)
        self.assertEqual(before, after)

    def test_refuses_ordered_atomic_semantics(self):
        src = assembly_storage_loop().replace(
            "%unused = OpAtomicIAdd %uint %dst %dev %c0 %val",
            "%unused = OpAtomicIAdd %uint %dst %dev %c1 %val",
        )
        before, after, count, _ = self._rewrite(src)
        self.assertEqual(count, 0)
        self.assertEqual(before, after)

    def test_refuses_missing_subgroup_arithmetic_capability(self):
        src = assembly_storage_loop().replace("OpCapability GroupNonUniformArithmetic\n", "")
        before, after, count, _ = self._rewrite(src)
        self.assertEqual(count, 0)
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
