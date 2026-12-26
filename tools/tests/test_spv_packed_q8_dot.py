"""Structure and Vulkan validation of packed signed byte dot contraction."""

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sweep"))
from spv_packed_q8_dot import RewriteError, rewrite, rewrite_asm


def assembly(form="bitfield", *, mixed=False, debug="", tail=""):
    # GLSL normally uses signed extracts; clspv can represent the same i32
    # arithmetic with unsigned types and arithmetic right shifts instead.
    ty = "%int" if form == "bitfield" else "%uint"
    body = []
    for side in "ab":
        for offset in (0, 8, 16, 24):
            word = f"%{side}"
            if form == "bitfield":
                body.append(f"%{side}{offset} = OpBitFieldSExtract {ty} {word} %c{offset} %c8")
            else:
                if offset != 24:
                    body.append(f"%{side}l{offset} = OpShiftLeftLogical {ty} {word} %c{24 - offset}")
                    word = f"%{side}l{offset}"
                body.append(f"%{side}{offset} = OpShiftRightArithmetic {ty} {word} %c24")
    b_ty = ty
    if mixed:
        b_ty = "%uint" if ty == "%int" else "%int"
        body = [line.replace(f"{ty} %b ", f"{ty} %bc ") for line in body]
        body.insert(0, f"%bc = OpBitcast {ty} %b")
    return f"""OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %buf
OpExecutionMode %main LocalSize 1 1 1
{debug}OpDecorate %buf DescriptorSet 0
OpDecorate %buf Binding 0
OpDecorate %data Block
OpMemberDecorate %data 0 Offset 0
OpMemberDecorate %data 1 Offset 4
OpMemberDecorate %data 2 Offset 8
%void = OpTypeVoid
%fun = OpTypeFunction %void
%uint = OpTypeInt 32 0
%int = OpTypeInt 32 1
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%c2 = OpConstant %uint 2
%c8 = OpConstant %uint 8
%c16 = OpConstant %uint 16
%c24 = OpConstant %uint 24
%data = OpTypeStruct {ty} {b_ty} {ty}
%bufptr = OpTypePointer StorageBuffer %data
%wordptr = OpTypePointer StorageBuffer {ty}
{f'%bptr = OpTypePointer StorageBuffer {b_ty}' if mixed else ''}
%buf = OpVariable %bufptr StorageBuffer
%main = OpFunction %void None %fun
%entry = OpLabel
%ap = OpAccessChain %wordptr %buf %c0
%bp = OpAccessChain {'%bptr' if mixed else '%wordptr'} %buf %c1
%out = OpAccessChain %wordptr %buf %c2
%a = OpLoad {ty} %ap
%b = OpLoad {b_ty} %bp
{chr(10).join(body)}
%p0 = OpIMul {ty} %a0 %b0
%p8 = OpIMul {ty} %b8 %a8
%p16 = OpIMul {ty} %a16 %b16
%p24 = OpIMul {ty} %b24 %a24
%s0 = OpIAdd {ty} %p16 %p0
%s1 = OpIAdd {ty} %p24 %p8
%dot = OpIAdd {ty} %s1 %s0
OpStore %out %dot
{tail}OpReturn
OpFunctionEnd
"""


class TestPackedQ8DotAssembly(unittest.TestCase):
    def test_contracts_signed_extracts_and_clspv_shifts(self):
        for form, ty in (("bitfield", "%int"), ("shift", "%uint")):
            with self.subTest(form=form):
                out, count = rewrite_asm(assembly(form))
                self.assertEqual(count, 1)
                self.assertIn(f"%dot = OpSDot {ty} %a %b PackedVectorFormat4x8Bit", out)
                self.assertIn("OpCapability DotProduct\nOpCapability DotProductInput4x8BitPacked\n", out)
                for op in ("OpBitFieldSExtract", "OpShift", "OpIMul", "OpIAdd", "OpExtension"):
                    self.assertNotIn(op, out)
                self.assertEqual(out.count("OpLoad"), 2)
                self.assertEqual(rewrite_asm(out), (out, 0))

    def test_chain_mixed_extraction_and_signedness(self):
        source = assembly("shift", mixed=True).replace(
            "%a8 = OpShiftRightArithmetic %uint %al8 %c24", "%a8 = OpBitFieldSExtract %uint %a %c8 %c8"
        ).replace("%p24 %p8", "%s0 %p24").replace("%s1 %s0", "%s1 %p8")
        out, count = rewrite_asm(source)
        self.assertEqual(count, 1)
        self.assertIn("%m2v_q8_dot_0 = OpBitcast %uint %b", out)
        self.assertIn("%dot = OpSDot %uint %a %m2v_q8_dot_0 PackedVectorFormat4x8Bit", out)
        self.assertNotIn("%bc =", out)
        self.assertNotIn("OpIAdd", out)
        # This shift was already dead before the pass; it is not a DCE target.
        self.assertIn("%al8 = OpShiftLeftLogical", out)

    def test_preserves_live_nodes_and_names(self):
        source = assembly("shift", debug='OpName %p0 "live product"\nOpName %p8 "dead product"\n',
                          tail="OpBranch %next\n%next = OpLabel\nOpStore %out %p0\n")
        out, count = rewrite_asm(source)
        self.assertEqual(count, 1)
        for result in ("p0", "a0", "b0", "al0", "bl0"):
            self.assertIn(f"%{result} = ", out)
        self.assertIn('OpName %p0 "live product"', out)
        self.assertNotIn("%p8", out)
        self.assertNotIn("%s0", out)
        self.assertEqual(rewrite_asm(out), (out, 0))

    def test_shared_subtree_is_deleted_only_after_both_replacements(self):
        source = assembly("shift", tail="%dot2 = OpIAdd %uint %s0 %s1\nOpStore %out %dot2\n")
        out, count = rewrite_asm(source)
        self.assertEqual(count, 2)
        self.assertEqual(out.count(" = OpSDot "), 2)
        self.assertEqual(out.count("OpCapability DotProduct\n"), 1)
        self.assertNotIn("OpIMul", out)
        self.assertNotIn("OpIAdd", out)

    def test_signed_pair_must_cover_same_four_lanes_of_same_words(self):
        source = assembly()
        for old, new in (
            ("%a0 %b0", "%a0 %b8"),
            ("%a16 %b16", "%a8 %b8"),
            ("%a %c16 %c8", "%a %c16 %c16"),
            ("%a %c16 %c8", "%a %c8 %c8"),
            ("%a %c16 %c8", "%b %c16 %c8"),
            ("OpBitFieldSExtract", "OpBitFieldUExtract"),
            ("%s1 %s0", "%p24 %s0"),
            ("%dot =", "OpBranch %sum\n%sum = OpLabel\n%dot ="),
            ("%c16 = OpConstant", "%c16 = OpSpecConstant"),
            ("%uint = OpTypeInt 32 0", "%uint = OpTypeInt 16 0"),
        ):
            with self.subTest(old=old, new=new):
                bad = source.replace(old, new, 1)
                self.assertEqual(rewrite_asm(bad), (bad, 0))
        bad = assembly("shift").replace("OpShiftRightArithmetic", "OpShiftRightLogical", 1)
        self.assertEqual(rewrite_asm(bad), (bad, 0))
        bad = assembly("shift").replace("%al8 %c24", "%al8 %c16", 1)
        self.assertEqual(rewrite_asm(bad), (bad, 0))

    def test_no_rewrite_through_decorated_operations(self):
        for target in ("dot", "s0", "p0", "a0", "al0"):
            for decoration in (f"OpDecorate %{target} RelaxedPrecision\n",
                               ("%group = OpDecorationGroup\nOpDecorate %group RelaxedPrecision\n"
                                f"OpGroupDecorate %group %{target}\n")):
                with self.subTest(decoration=decoration):
                    source = assembly("shift", debug=decoration)
                    self.assertEqual(rewrite_asm(source), (source, 0))

    def test_prior_version_adds_extension_without_duplicates(self):
        for declarations in ("", 'OpCapability DotProductKHR\nOpExtension "SPV_KHR_integer_dot_product"\n'):
            source = "; SPIR-V\n; Version: 1.5\n" + assembly().replace("OpMemoryModel", declarations + "OpMemoryModel")
            out, count = rewrite_asm(source)
            self.assertEqual(count, 1)
            self.assertEqual(out.count("OpCapability DotProductKHR\n"), 1)
            self.assertEqual(out.count('OpExtension "SPV_KHR_integer_dot_product"'), 1)
            self.assertLess(out.index("OpCapability DotProductInput4x8BitPackedKHR"), out.index("OpExtension"))
            self.assertIn("OpSDotKHR %int %a %b PackedVectorFormat4x8BitKHR", out)

    def test_quoted_multiline_debug_text_is_opaque(self):
        source = assembly(debug='%file = OpString "test"\nOpSource GLSL 450 %file "text; %p0\n'
                                'OpDecorate %dot RelaxedPrecision"\n')
        out, count = rewrite_asm(source)
        self.assertEqual(count, 1)
        self.assertIn('"text; %p0\nOpDecorate %dot RelaxedPrecision"', out)
        self.assertNotIn("%p0 =", out)

    def test_failed_validation_does_not_replace_input(self):
        calls = []

        def tool(name, *args):
            calls.append(name)
            if name == "spirv-dis":
                return assembly()
            if name == "spirv-as":
                args[-1].write_bytes(b"candidate")
                return ""
            raise RewriteError("validation failed")

        # A stand-in header exercises the wrapper transaction, not SPIR-V validity.
        header = struct.pack("<5I", 0x07230203, 0x10600, 0, 1, 0)
        with tempfile.TemporaryDirectory() as tmp, patch("spv_packed_q8_dot._tool", side_effect=tool):
            path = Path(tmp) / "shader.spv"
            path.write_bytes(header)
            with self.assertRaisesRegex(RewriteError, "validation failed"):
                rewrite(path)
            self.assertEqual(path.read_bytes(), header)
        self.assertEqual(calls, ["spirv-dis", "spirv-as", "spirv-val"])

    def test_no_match_does_not_reassemble(self):
        source = assembly().replace("%a0 %b0", "%a0 %b8")
        header = struct.pack("<5I", 0x07230203, 0x10500, 0, 1, 0)
        with tempfile.TemporaryDirectory() as tmp, patch("spv_packed_q8_dot._tool", return_value=source) as tool:
            path = Path(tmp) / "shader.spv"
            path.write_bytes(header)
            self.assertEqual(rewrite(path), {"packed_q8_dots": 0})
            self.assertEqual(path.read_bytes(), header)
            tool.assert_called_once_with("spirv-dis", "--raw-id", path)


def spirv_tool(name):
    return os.environ.get(name.upper().replace("-", "_"), name)


@unittest.skipUnless(all(shutil.which(spirv_tool(x)) for x in ("spirv-as", "spirv-val", "spirv-dis")),
                     "requires SPIRV-Tools")
class TestPackedQ8DotBinary(unittest.TestCase):
    def test_vulkan13_validation_version_preservation_and_idempotence(self):
        for version in (5, 6):
            for form, mixed in (("bitfield", False), ("shift", False), ("shift", True)):
                with self.subTest(version=version, form=form, mixed=mixed), tempfile.TemporaryDirectory() as tmp:
                    asm, spv = (Path(tmp) / name for name in ("in.spvasm", "in.spv"))
                    asm.write_text(assembly(form, mixed=mixed), encoding="utf-8")
                    subprocess.run([spirv_tool("spirv-as"), "--target-env", f"spv1.{version}", asm, "-o", spv],
                                   check=True, capture_output=True, text=True)
                    val = [spirv_tool("spirv-val"), "--target-env", "vulkan1.3", spv]
                    subprocess.run(val, check=True, capture_output=True, text=True)
                    self.assertEqual(rewrite(spv), {"packed_q8_dots": 1})
                    subprocess.run(val, check=True, capture_output=True, text=True)
                    data = spv.read_bytes()
                    self.assertEqual(struct.unpack_from("<I", data, 4)[0], 0x10000 | (version << 8))
                    out = subprocess.check_output([spirv_tool("spirv-dis"), spv], text=True)
                    self.assertIn("OpSDot", out)
                    self.assertIn("PackedVectorFormat4x8Bit", out)
                    self.assertEqual("SPV_KHR_integer_dot_product" in out, version < 6)
                    self.assertNotIn("OpIMul", out)
                    self.assertEqual(rewrite(spv), {"packed_q8_dots": 0})
                    self.assertEqual(spv.read_bytes(), data)


if __name__ == "__main__":
    unittest.main()
