"""Exact SPIR-V structural cases for dead Workgroup variable pruning."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "sweep")]
from dead_wg_var_abba import DEAD, assembly, function_ops  # noqa: E402
from spv_dead_wg_var import prune  # noqa: E402


@unittest.skipUnless(all(shutil.which(x) for x in ("spirv-as", "spirv-val", "spirv-dis")),
                     "requires SPIRV-Tools")
class TestDeadWorkgroupVars(unittest.TestCase):
    def _rewrite(self, source):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asm, before, after = (root / n for n in ("fixture.spvasm", "before.spv", "after.spv"))
            asm.write_text(source, encoding="utf-8")
            subprocess.run(["spirv-as", "--target-env", "vulkan1.3", asm, "-o", before], check=True,
                           capture_output=True, text=True)
            base = before.read_bytes()
            rewritten, variables, stores = prune(base)
            after.write_bytes(rewritten)
            for path in (before, after):
                subprocess.run(["spirv-val", "--target-env", "vulkan1.3", path], check=True,
                               capture_output=True, text=True)
            self.assertEqual(prune(rewritten), (rewritten, 0, 0))
            return base, rewritten, variables, stores, \
                subprocess.check_output(["spirv-dis", after], text=True)

    def test_dead_workgroup_variables_and_stores_removed(self):
        before, after, variables, stores, text = self._rewrite(assembly())
        self.assertEqual((variables, stores), (DEAD, DEAD))
        a, b = function_ops(before), function_ops(after)
        self.assertEqual(a["variables"] - b["variables"], DEAD)
        self.assertEqual(a["stores"] - b["stores"], DEAD)
        # %acc is stored in the exit block and loaded right after: it lives
        self.assertIn("OpVariable %_ptr_Workgroup_uint Workgroup", text)
        self.assertIn("OpLoad %uint", text)

    def test_atomic_use_keeps_variable(self):
        source = assembly().replace(
            "%acc = OpVariable %wgword Workgroup",
            "%scope = OpConstant %uint 2\n%sem = OpConstant %uint 0\n"
            "%acc = OpVariable %wgword Workgroup")
        source = source.replace(
            "OpStore %dead0 %carry0",
            "%old = OpAtomicIAdd %uint %dead0 %scope %sem %carry0\n"
            "OpStore %dead0 %carry0")
        _, _, variables, _, _ = self._rewrite(source)
        self.assertEqual(variables, DEAD - 1)

    def test_called_pointer_keeps_variable(self):
        source = assembly().replace(
            "%main = OpFunction %void None %fn",
            "%helper_ty = OpTypeFunction %void %wgword\n"
            "%helper = OpFunction %void None %helper_ty\n"
            "%harg = OpFunctionParameter %wgword\n"
            "%hentry = OpLabel\nOpReturn\nOpFunctionEnd\n"
            "%main = OpFunction %void None %fn")
        source = source.replace(
            "OpStore %dead0 %carry0",
            "%called = OpFunctionCall %void %helper %dead0\n"
            "OpStore %dead0 %carry0")
        _, _, variables, _, _ = self._rewrite(source)
        self.assertEqual(variables, DEAD - 1)

    def test_write_through_copy_removes_variable_and_copy(self):
        source = assembly().replace(
            "OpStore %dead0 %carry0",
            "%slot = OpCopyObject %wgword %dead0\nOpStore %slot %carry0")
        _, _, variables, stores, text = self._rewrite(source)
        self.assertEqual((variables, stores), (DEAD, DEAD))
        self.assertNotIn("OpCopyObject", text)

    def test_derived_pointer_read_keeps_variable(self):
        source = assembly().replace(
            "OpStore %dead0 %carry0",
            "OpStore %dead0 %carry0\n%slot = OpCopyObject %wgword %dead0\n"
            "%peek = OpLoad %uint %slot")
        _, _, variables, _, _ = self._rewrite(source)
        self.assertEqual(variables, DEAD - 1)

    def test_copy_memory_source_keeps_variable(self):
        source = assembly().replace(
            "OpStore %dead0 %carry0",
            "OpStore %dead0 %carry0\nOpCopyMemory %acc %dead0")
        _, _, variables, _, _ = self._rewrite(source)
        self.assertEqual(variables, DEAD - 1)

    def test_private_variables_untouched(self):
        source = assembly().replace(
            "%wgword = OpTypePointer Workgroup %uint",
            "%wgword = OpTypePointer Workgroup %uint\n"
            "%pword = OpTypePointer Private %uint")
        source = source.replace(
            "%acc = OpVariable %wgword Workgroup",
            "%acc = OpVariable %wgword Workgroup\n"
            "%deadpriv = OpVariable %pword Private")
        source = source.replace(
            "OpStore %dead0 %carry0",
            "OpStore %dead0 %carry0\nOpStore %deadpriv %carry0")
        source = source.replace("%dead7", "%dead7 %deadpriv", 1)
        _, after, variables, _, text = self._rewrite(source)
        self.assertEqual(variables, DEAD)
        self.assertIn("Private", text)

    @staticmethod
    def _array_fixture():
        # Only %dead0 needs the array and its pointer type.
        source = assembly().replace(
            "%dead0 = OpVariable %wgword Workgroup",
            "%array = OpTypeArray %uint %one\n"
            "%wgarray = OpTypePointer Workgroup %array\n"
            "%dead0 = OpVariable %wgarray Workgroup")
        return source.replace(
            "OpStore %dead0 %carry0",
            "%slot = OpAccessChain %wgword %dead0 %zero\nOpStore %slot %carry0")

    def test_access_chain_read_keeps_variable(self):
        source = self._array_fixture().replace(
            "OpStore %slot %carry0",
            "OpStore %slot %carry0\n%peek = OpLoad %uint %slot")
        _, _, variables, stores, text = self._rewrite(source)
        self.assertEqual((variables, stores), (DEAD - 1, DEAD - 1))
        self.assertIn("OpTypeArray", text)

    def test_types_pruned_with_the_variable(self):
        _, _, variables, stores, text = self._rewrite(self._array_fixture())
        self.assertEqual((variables, stores), (DEAD, DEAD))
        self.assertNotIn("OpTypeArray", text)


if __name__ == "__main__":
    unittest.main()
