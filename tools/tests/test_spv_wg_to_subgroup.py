"""Unit, structural, and soundness tests for spv_wg_to_subgroup."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "sweep")]
from spv_wg_to_subgroup import fold  # noqa: E402
from spv_wg_to_subgroup_abba import (  # noqa: E402
    assembly_wg_2d_float,
    assembly_wg_butterfly_loop,
    assembly_wg_rotations,
    module_stats,
)


def _assemble_and_fold(source):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        asm = root / "in.spvasm"
        before = root / "before.spv"
        after = root / "after.spv"
        asm.write_text(source, encoding="utf-8")
        subprocess.run(
            ["spirv-as", "--target-env", "vulkan1.3", str(asm), "-o", str(before)],
            check=True, capture_output=True, text=True,
        )
        raw = before.read_bytes()
        opt, loads, barriers = fold(raw)
        after.write_bytes(opt)
        for mod in (before, after):
            subprocess.run(
                ["spirv-val", "--target-env", "vulkan1.3", str(mod)],
                check=True, capture_output=True, text=True,
            )
        dis = subprocess.check_output(["spirv-dis", str(after)], text=True)
        return raw, opt, loads, barriers, dis


class TestWgToSubgroupMalformed(unittest.TestCase):
    def test_malformed_input_is_unchanged(self):
        for bad in (b"", b"\x00" * 16, b"\x00" * 20, b"\x03\x02\x23\x07" + b"\x00" * 17):
            out, loads, barriers = fold(bad)
            self.assertEqual((loads, barriers), (0, 0))
            self.assertEqual(out, bad)


@unittest.skipUnless(
    all(shutil.which(p) for p in ("spirv-as", "spirv-val", "spirv-dis")),
    "requires SPIRV-Tools",
)
class TestWgToSubgroupSpirv(unittest.TestCase):
    def test_1d_rotations_promotes_shuffles_and_removes_barriers_and_var(self):
        before, after, loads, barriers, dis = _assemble_and_fold(assembly_wg_rotations(4))
        self.assertEqual(loads, 4)
        self.assertEqual(barriers, 8)
        bs, af = module_stats(before), module_stats(after)
        self.assertEqual((bs["wg_vars"], bs["barriers"], bs["shuffles"]), (1, 8, 0))
        self.assertEqual((af["wg_vars"], af["barriers"], af["shuffles"]), (0, 0, 4))
        self.assertNotIn("Workgroup", dis.split("= OpFunction")[1])
        # Idempotent on second invocation.
        again, l2, b2 = fold(after)
        self.assertEqual((l2, b2, again), (0, 0, after))

    def test_butterfly_loop_promotes_shuffle_xor_and_removes_loop_barriers(self):
        before, after, loads, barriers, _ = _assemble_and_fold(assembly_wg_butterfly_loop(2))
        self.assertEqual(loads, 1)
        self.assertEqual(barriers, 2)
        bs, af = module_stats(before), module_stats(after)
        self.assertEqual((bs["wg_vars"], bs["barriers"], bs["shuffle_xors"]), (1, 2, 0))
        self.assertEqual((af["wg_vars"], af["barriers"], af["shuffle_xors"]), (0, 0, 1))
        again, l2, b2 = fold(after)
        self.assertEqual((l2, b2, again), (0, 0, after))

    def test_2d_float_array_promotes_mixed_shuffle_xor_and_broadcast(self):
        before, after, loads, barriers, _ = _assemble_and_fold(assembly_wg_2d_float())
        self.assertEqual(loads, 3)
        self.assertEqual(barriers, 5)
        bs, af = module_stats(before), module_stats(after)
        self.assertEqual((bs["wg_vars"], bs["barriers"]), (1, 5))
        self.assertEqual((af["wg_vars"], af["barriers"], af["shuffle_xors"], af["shuffles"]), (0, 0, 2, 1))

    def test_strips_opname_for_removed_var_and_chains_cleanly(self):
        asm = assembly_wg_rotations(2).replace(
            "OpDecorate %gid BuiltIn GlobalInvocationId",
            'OpName %tile "tile"\nOpName %p0 "p0"\nOpName %self_idx "self_idx"\n'
            "OpDecorate %gid BuiltIn GlobalInvocationId",
        )
        _, after, loads, barriers, _ = _assemble_and_fold(asm)
        self.assertEqual((loads, barriers), (2, 4))
        # spirv-val already passed inside _assemble_and_fold.
        self.assertEqual(module_stats(after)["wg_vars"], 0)

    def test_preserves_barrier_when_other_workgroup_var_survives(self):
        # Add a second Workgroup variable accessed across subgroups (via %idx & 63):
        # %tile is promoted to shuffles, but %other survives so barriers MUST stay.
        asm = assembly_wg_rotations(2).replace(
            "%tile = OpVariable %wgp Workgroup",
            "%tile = OpVariable %wgp Workgroup\n%other = OpVariable %wgp Workgroup",
        ).replace(
            "OpEntryPoint GLCompute %main \"main\" %gid %sgid %lane %sgsize %inb %out %tile",
            "OpEntryPoint GLCompute %main \"main\" %gid %sgid %lane %sgsize %inb %out %tile %other",
        ).replace(
            "%val0 = OpLoad %u32 %sp",
            "%val0 = OpLoad %u32 %sp\n%op_w = OpAccessChain %wgep %other %ln\nOpStore %op_w %val0",
        ).replace(
            "OpStore %op3 %val2",
            "%op_r = OpAccessChain %wgep %other %c0\n%ov = OpLoad %u32 %op_r\n"
            "%vfin = OpIAdd %u32 %val2 %ov\nOpStore %op3 %vfin",
        )
        before, after, loads, barriers, _ = _assemble_and_fold(asm)
        self.assertEqual(loads, 2)
        self.assertEqual(barriers, 0)
        af = module_stats(after)
        self.assertEqual(af["wg_vars"], 1)
        self.assertEqual(af["barriers"], module_stats(before)["barriers"])
        self.assertEqual(af["shuffles"], 2)

    def test_preserves_barrier_on_rw_storage_buffer_war_hazard(self):
        # Same StorageBuffer (%inb) is both read before and written after the barrier:
        # barriers must be kept to avoid any WAR execution-order race, while %tile still promotes.
        asm = assembly_wg_rotations(2).replace(
            "%op3 = OpAccessChain %up %out %c0 %o3\nOpStore %op0 %sg\nOpStore %op1 %ln\nOpStore %op2 %sz\nOpStore %op3 %val2",
            "%op3 = OpAccessChain %up %out %c0 %o3\nOpStore %op0 %sg\nOpStore %op1 %ln\nOpStore %op2 %sz\nOpStore %op3 %val2\nOpStore %sp %val2",
        )
        before, after, loads, barriers, _ = _assemble_and_fold(asm)
        self.assertEqual(loads, 2)
        self.assertEqual(barriers, 0)
        self.assertEqual(module_stats(after)["barriers"], module_stats(before)["barriers"])

    def test_preserves_barrier_with_uniform_memory_semantics(self):
        # Barrier semantics 328 = AcquireRelease(8) | UniformMemory(64) | WorkgroupMemory(256).
        asm = assembly_wg_rotations(2).replace("%sem = OpConstant %u32 264", "%sem = OpConstant %u32 328")
        before, after, loads, barriers, _ = _assemble_and_fold(asm)
        self.assertEqual(loads, 2)
        self.assertEqual(barriers, 0)
        self.assertEqual(module_stats(after)["barriers"], module_stats(before)["barriers"])

    def test_refuses_cross_subgroup_index_and_growing_loop_iv(self):
        # 1. Reading constant slot 0 of tile (cross-subgroup access when sg > 0) must be refused.
        cross = assembly_wg_rotations(2).replace(
            "%q0 = OpAccessChain %wgep %tile %peer_idx0",
            "%q0 = OpAccessChain %wgep %tile %c0",
        )
        raw, opt, loads, barriers, _ = _assemble_and_fold(cross)
        self.assertEqual((loads, barriers, opt), (0, 0, raw))

        # 2. Growing loop IV (OpShiftLeftLogical instead of OpShiftRightLogical) cannot be proven < SubgroupSize.
        growing = assembly_wg_butterfly_loop(1).replace(
            "%off_next = OpShiftRightLogical %u32 %off %c1",
            "%off_next = OpShiftLeftLogical %u32 %off %c1",
        )
        raw2, opt2, l2, b2, _ = _assemble_and_fold(growing)
        self.assertEqual((l2, b2, opt2), (0, 0, raw2))

    def test_refuses_write_only_workgroup_var(self):
        # Write-only Workgroup variable (no OpLoad) is out of scope (left for dead-wg-var passes).
        asm = """OpCapability Shader
OpCapability GroupNonUniform
OpCapability GroupNonUniformShuffle
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %sgid %lane %sgsize %inb %out %tile
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %sgid BuiltIn SubgroupId
OpDecorate %lane BuiltIn SubgroupLocalInvocationId
OpDecorate %sgsize BuiltIn SubgroupSize
OpDecorate %arr ArrayStride 4
OpMemberDecorate %blk 0 Offset 0
OpDecorate %blk Block
OpDecorate %inb DescriptorSet 0
OpDecorate %inb Binding 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 1
%void = OpTypeVoid
%u32 = OpTypeInt 32 0
%v3 = OpTypeVector %u32 3
%arr = OpTypeRuntimeArray %u32
%blk = OpTypeStruct %arr
%bp = OpTypePointer StorageBuffer %blk
%up = OpTypePointer StorageBuffer %u32
%gp = OpTypePointer Input %v3
%ip = OpTypePointer Input %u32
%c0 = OpConstant %u32 0
%c2 = OpConstant %u32 2
%c64 = OpConstant %u32 64
%sem = OpConstant %u32 264
%wgarr = OpTypeArray %u32 %c64
%wgp = OpTypePointer Workgroup %wgarr
%wgep = OpTypePointer Workgroup %u32
%fn = OpTypeFunction %void
%gid = OpVariable %gp Input
%sgid = OpVariable %ip Input
%lane = OpVariable %ip Input
%sgsize = OpVariable %ip Input
%inb = OpVariable %bp StorageBuffer
%out = OpVariable %bp StorageBuffer
%tile = OpVariable %wgp Workgroup
%main = OpFunction %void None %fn
%entry = OpLabel
%g = OpLoad %v3 %gid
%idx = OpCompositeExtract %u32 %g 0
%sg = OpLoad %u32 %sgid
%ln = OpLoad %u32 %lane
%sz = OpLoad %u32 %sgsize
%sgbase = OpIMul %u32 %sg %sz
%self_idx = OpIAdd %u32 %sgbase %ln
%sp = OpAccessChain %up %inb %c0 %idx
%v = OpLoad %u32 %sp
%wp = OpAccessChain %wgep %tile %self_idx
OpStore %wp %v
OpControlBarrier %c2 %c2 %sem
%op = OpAccessChain %up %out %c0 %idx
OpStore %op %v
OpReturn
OpFunctionEnd
"""
        raw, opt, loads, barriers, _ = _assemble_and_fold(asm)
        self.assertEqual((loads, barriers, opt), (0, 0, raw))

    def test_refuses_missing_capability_volatile_coherent_and_escape(self):
        base = assembly_wg_rotations(2)
        # 1. Missing GroupNonUniformShuffle capability.
        nocap = base.replace("OpCapability GroupNonUniformShuffle\n", "")
        raw, opt, l1, b1, _ = _assemble_and_fold(nocap)
        self.assertEqual((l1, b1, opt), (0, 0, raw))

        # 2. Volatile load.
        vol = base.replace("%pv0 = OpLoad %u32 %q0", "%pv0 = OpLoad %u32 %q0 Volatile")
        raw, opt, l2, b2, _ = _assemble_and_fold(vol)
        self.assertEqual((l2, b2, opt), (0, 0, raw))

        # 3. Coherent decoration on Workgroup variable.
        coh = base.replace(
            "OpDecorate %out Binding 1",
            "OpDecorate %out Binding 1\nOpDecorate %tile Coherent",
        )
        raw, opt, l3, b3, _ = _assemble_and_fold(coh)
        self.assertEqual((l3, b3, opt), (0, 0, raw))

        # 4. Pointer escape via OpCopyObject.
        esc = base.replace(
            "OpStore %p0 %val0",
            "%alias = OpCopyObject %wgep %p0\nOpStore %alias %val0",
        )
        raw, opt, l4, b4, _ = _assemble_and_fold(esc)
        self.assertEqual((l4, b4, opt), (0, 0, raw))

        # 5. Missing publish barrier between store and load.
        nobar = base.replace("OpControlBarrier %c2 %c2 %sem\n%peer_lane0", "%peer_lane0")
        raw, opt, l5, b5, _ = _assemble_and_fold(nobar)
        self.assertEqual((l5, b5, opt), (0, 0, raw))


if __name__ == "__main__":
    unittest.main()
