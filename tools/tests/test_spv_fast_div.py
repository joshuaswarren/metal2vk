"""Unit, structural, soundness, and mathematical parity tests for spv_fast_div."""

from pathlib import Path
from random import Random
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "sweep")]
from spv_fast_div import fold  # noqa: E402
from spv_fast_div_abba import (  # noqa: E402
    assembly_loop_divmod_nd,
    assembly_loop_udiv_only,
    assembly_straight_line_multi_div,
    function_stats,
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
        opt, count = fold(raw)
        after.write_bytes(opt)
        for mod in (before, after):
            subprocess.run(
                ["spirv-val", "--target-env", "vulkan1.3", str(mod)],
                check=True, capture_output=True, text=True,
            )
        dis = subprocess.check_output(["spirv-dis", str(after)], text=True)
        return raw, opt, count, dis


class TestFastDivMath(unittest.TestCase):
    def test_reciprocal_formula_exact_across_boundaries_and_random(self):
        """Verify 32-bit unsigned reciprocal + 1-step correction across edge cases."""
        divisors = [
            1, 2, 3, 4, 5, 7, 13, 17, 31, 32, 33, 255, 256, 257,
            0xFFFF, 0x10000, 0x10001,
            0x7FFFFFFE, 0x7FFFFFFF, 0x80000000, 0x80000001, 0x80000002,
            0xFFFFFFFE, 0xFFFFFFFF,
        ]
        base_xs = [
            0, 1, 2, 3, 0xFFFF, 0x10000, 0x7FFFFFFE, 0x7FFFFFFF,
            0x80000000, 0x80000001, 0xFFFFFFFE, 0xFFFFFFFF,
        ]
        rng = Random(18128)
        for d in divisors:
            m = 0xFFFFFFFF // d
            xs = set(base_xs)
            for k in (d - 1, d, d + 1, (2 * d - 1) & 0xFFFFFFFF, (2 * d) & 0xFFFFFFFF):
                if 0 <= k <= 0xFFFFFFFF:
                    xs.add(k)
            for _ in range(40):
                xs.add(rng.getrandbits(32))
            for x in xs:
                q0 = (x * m) >> 32
                q0d = q0 * d
                self.assertLessEqual(q0d, x, f"q0*d overflowed/exceeded x for x={x}, d={d}")
                r0 = x - q0d
                ge = r0 >= d
                q = (q0 + 1) if ge else q0
                r = (r0 - d) if ge else r0
                exp_q, exp_r = divmod(x, d)
                self.assertEqual((q, r), (exp_q, exp_r), f"mismatch for x={x}, d={d}")

    def test_malformed_input_is_unchanged(self):
        for bad in (b"", b"\x00" * 16, b"\x00" * 20, b"\x03\x02\x23\x07" + b"\x00" * 17):
            out, count = fold(bad)
            self.assertEqual(count, 0)
            self.assertEqual(out, bad)


@unittest.skipUnless(
    all(shutil.which(p) for p in ("spirv-as", "spirv-val", "spirv-dis")),
    "requires SPIRV-Tools",
)
class TestFastDivSpirv(unittest.TestCase):
    def test_loop_divmod_hoists_once_and_shares_umul_extended(self):
        before, after, count, dis = _assemble_and_fold(assembly_loop_divmod_nd())
        self.assertEqual(count, 4)
        bs, af = function_stats(before), function_stats(after)
        self.assertEqual((bs["udivs"], bs["umods"], bs["umul_extended"]), (2, 2, 0))
        # Two hoisted reciprocals in preheader, zero OpUMod, two shared OpUMulExtended in body.
        self.assertEqual((af["udivs"], af["umods"], af["umul_extended"]), (2, 0, 2))
        # Both hoisted OpUDivs must appear before OpLoopMerge (in preheader).
        merge_pos = dis.index("OpLoopMerge")
        self.assertEqual(dis[:merge_pos].count("OpUDiv"), 2)
        self.assertEqual(dis[merge_pos:].count("OpUDiv"), 0)
        self.assertEqual(dis[merge_pos:].count("OpUMod"), 0)
        self.assertIn("OpUGreaterThanEqual", dis)
        self.assertNotIn("OpSGreaterThanEqual", dis)
        # Idempotent on re-invocation.
        again, count2 = fold(after)
        self.assertEqual(count2, 0)
        self.assertEqual(again, after)

    def test_loop_udiv_only_rewrites_and_is_idempotent(self):
        before, after, count, _ = _assemble_and_fold(assembly_loop_udiv_only())
        self.assertEqual(count, 1)
        bs, af = function_stats(before), function_stats(after)
        self.assertEqual((bs["udivs"], bs["umul_extended"]), (1, 0))
        self.assertEqual((af["udivs"], af["umul_extended"]), (1, 1))
        again, count2 = fold(after)
        self.assertEqual(count2, 0)
        self.assertEqual(again, after)

    def test_straight_line_threshold_and_skip_below(self):
        before, after, count, _ = _assemble_and_fold(assembly_straight_line_multi_div(4))
        self.assertEqual(count, 8)
        bs, af = function_stats(before), function_stats(after)
        self.assertEqual((bs["udivs"], bs["umods"], bs["umul_extended"]), (4, 4, 0))
        self.assertEqual((af["udivs"], af["umods"], af["umul_extended"]), (1, 0, 4))
        again, count2 = fold(after)
        self.assertEqual(count2, 0)
        self.assertEqual(again, after)

        # Two distinct dividends is below threshold (3): stays byte-identical.
        raw2, opt2, count_small, _ = _assemble_and_fold(assembly_straight_line_multi_div(2))
        self.assertEqual(count_small, 0)
        self.assertEqual(raw2, opt2)

    def test_nested_loop_hoists_to_outermost_preheader(self):
        asm = """OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %inb %out
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %arr ArrayStride 4
OpMemberDecorate %blk 0 Offset 0
OpDecorate %blk Block
OpDecorate %inb DescriptorSet 0
OpDecorate %inb Binding 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 1
%void = OpTypeVoid
%bool = OpTypeBool
%u32 = OpTypeInt 32 0
%v3 = OpTypeVector %u32 3
%arr = OpTypeRuntimeArray %u32
%blk = OpTypeStruct %arr
%bp = OpTypePointer StorageBuffer %blk
%up = OpTypePointer StorageBuffer %u32
%gp = OpTypePointer Input %v3
%fn = OpTypeFunction %void
%c0 = OpConstant %u32 0
%c1 = OpConstant %u32 1
%c8 = OpConstant %u32 8
%gid = OpVariable %gp Input
%inb = OpVariable %bp StorageBuffer
%out = OpVariable %bp StorageBuffer
%main = OpFunction %void None %fn
%entry = OpLabel
%g = OpLoad %v3 %gid
%idx = OpCompositeExtract %u32 %g 0
%dp = OpAccessChain %up %inb %c0 %c0
%d_outer = OpLoad %u32 %dp
OpBranch %ohdr
%ohdr = OpLabel
%oi = OpPhi %u32 %c0 %entry %oinext %olatch
%oacc = OpPhi %u32 %c0 %entry %oaccnext %olatch
%ocond = OpULessThan %bool %oi %c8
OpLoopMerge %oexit %olatch None
OpBranchConditional %ocond %obody %oexit
%obody = OpLabel
%d_inner = OpIAdd %u32 %d_outer %oi
OpBranch %ihdr
%ihdr = OpLabel
%ii = OpPhi %u32 %c0 %obody %iinext %ilatch
%iacc = OpPhi %u32 %oacc %obody %iaccnext %ilatch
%icond = OpULessThan %bool %ii %c8
OpLoopMerge %iexit %ilatch None
OpBranchConditional %icond %ibody %iexit
%ibody = OpLabel
%val = OpIAdd %u32 %idx %ii
%q1 = OpUDiv %u32 %val %d_outer
%q2 = OpUDiv %u32 %q1 %d_inner
%iaccnext = OpIAdd %u32 %iacc %q2
OpBranch %ilatch
%ilatch = OpLabel
%iinext = OpIAdd %u32 %ii %c1
OpBranch %ihdr
%iexit = OpLabel
%oaccnext = OpCopyObject %u32 %iacc
OpBranch %olatch
%olatch = OpLabel
%oinext = OpIAdd %u32 %oi %c1
OpBranch %ohdr
%oexit = OpLabel
%op = OpAccessChain %up %out %c0 %idx
OpStore %op %oacc
OpReturn
OpFunctionEnd
"""
        _, after, count, dis = _assemble_and_fold(asm)
        self.assertEqual(count, 2)
        first_merge = dis.index("OpLoopMerge")
        second_merge = dis.index("OpLoopMerge", first_merge + 1)
        # d_outer reciprocal hoisted before outer OpLoopMerge; d_inner before inner OpLoopMerge.
        self.assertEqual(dis[:first_merge].count("OpUDiv"), 1)
        self.assertEqual(dis[first_merge:second_merge].count("OpUDiv"), 1)
        self.assertEqual(dis[second_merge:].count("OpUDiv"), 0)

    def test_refuses_constants_loop_varying_signed_and_decorated(self):
        # 1. Compile-time constant divisor stays untouched.
        const_div = assembly_loop_udiv_only().replace("%q = OpUDiv %u32 %x %d0", "%q = OpUDiv %u32 %x %c64")
        raw, opt, count, _ = _assemble_and_fold(const_div)
        self.assertEqual((count, raw), (0, opt))

        # 2. Loop-varying divisor stays untouched.
        varying = assembly_loop_udiv_only().replace(
            "%q = OpUDiv %u32 %x %d0",
            "%dv = OpIAdd %u32 %i %c1\n%q = OpUDiv %u32 %x %dv",
        )
        raw, opt, count, _ = _assemble_and_fold(varying)
        self.assertEqual((count, raw), (0, opt))

        # 3. Signed OpSDiv stays untouched.
        signed = assembly_loop_udiv_only().replace("OpUDiv", "OpSDiv")
        raw, opt, count, _ = _assemble_and_fold(signed)
        self.assertEqual((count, raw), (0, opt))

        # 4. Decorated OpUDiv result stays untouched.
        decorated = assembly_loop_udiv_only().replace(
            "OpDecorate %out Binding 2",
            "OpDecorate %out Binding 2\nOpDecorate %q RelaxedPrecision",
        )
        raw, opt, count, _ = _assemble_and_fold(decorated)
        self.assertEqual((count, raw), (0, opt))

    def test_refuses_multi_predecessor_preheader_and_selection_merge_preheader(self):
        # 1. Single external predecessor ending in OpSelectionMerge + OpBranchConditional.
        sel_pre = assembly_loop_udiv_only().replace(
            "OpBranch %hdr\n%hdr = OpLabel",
            "%skip = OpIEqual %bool %d0 %c0\nOpSelectionMerge %after None\n"
            "OpBranchConditional %skip %after %hdr\n%hdr = OpLabel",
        ).replace(
            "%exit = OpLabel\n%op = OpAccessChain %up %out %c0 %idx\nOpStore %op %acc\nOpReturn",
            "%exit = OpLabel\nOpBranch %after\n%after = OpLabel\n"
            "%final = OpPhi %u32 %c0 %entry %acc %exit\n"
            "%op = OpAccessChain %up %out %c0 %idx\nOpStore %op %final\nOpReturn",
        )
        raw, opt, count, _ = _assemble_and_fold(sel_pre)
        self.assertEqual((count, raw), (0, opt))

        # 2. Loop header with two external predecessors (%left and %right).
        multi_pred = assembly_loop_udiv_only().replace(
            "OpBranch %hdr\n%hdr = OpLabel\n"
            "%i = OpPhi %u32 %c0 %entry %inext %latch\n"
            "%acc = OpPhi %u32 %c0 %entry %accnext %latch\n"
            "%x = OpPhi %u32 %x0 %entry %xnext %latch",
            "%bit = OpIEqual %bool %idx %c0\nOpSelectionMerge %hdr None\n"
            "OpBranchConditional %bit %left %right\n"
            "%left = OpLabel\n%xL = OpIAdd %u32 %x0 %c1\nOpBranch %hdr\n"
            "%right = OpLabel\nOpBranch %hdr\n"
            "%hdr = OpLabel\n"
            "%i = OpPhi %u32 %c0 %left %c0 %right %inext %latch\n"
            "%acc = OpPhi %u32 %c0 %left %c0 %right %accnext %latch\n"
            "%x = OpPhi %u32 %xL %left %x0 %right %xnext %latch",
        )
        raw2, opt2, count2, _ = _assemble_and_fold(multi_pred)
        self.assertEqual((count2, raw2), (0, opt2))

    def test_does_not_reuse_block_decorated_pair_struct(self):
        # Module already has a Block-decorated OpTypeStruct %u32 %u32; pass must emit a fresh undecorated one.
        asm = assembly_loop_udiv_only().replace(
            "%blk = OpTypeStruct %arr",
            "%blk = OpTypeStruct %arr\n%badpair = OpTypeStruct %u32 %u32",
        ).replace(
            "OpDecorate %blk Block",
            "OpDecorate %blk Block\nOpMemberDecorate %badpair 0 Offset 0\n"
            "OpMemberDecorate %badpair 1 Offset 4\nOpDecorate %badpair Block",
        )
        _, after, count, dis = _assemble_and_fold(asm)
        self.assertEqual(count, 1)
        # spirv-val already passed in _assemble_and_fold; confirm two distinct pair structs exist.
        self.assertGreaterEqual(dis.count("OpTypeStruct %uint %uint"), 2)
        again, count2 = fold(after)
        self.assertEqual((count2, again), (0, after))


if __name__ == "__main__":
    unittest.main()
