"""Exact SPIR-V structural cases for barrier-bracketed atomic batching."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "sweep")]
from workgroup_atomics_abba import SITES, assembly, function_ops  # noqa: E402
from spv_workgroup_atomics import fold  # noqa: E402


@unittest.skipUnless(all(shutil.which(x) for x in ("spirv-as", "spirv-val", "spirv-dis")),
                     "requires SPIRV-Tools")
class TestWorkgroupAtomics(unittest.TestCase):
    def _rewrite(self, source):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asm, before, after = (root / n for n in ("fixture.spvasm", "before.spv", "after.spv"))
            asm.write_text(source, encoding="utf-8")
            subprocess.run(["spirv-as", "--target-env", "vulkan1.3", asm, "-o", before], check=True,
                           capture_output=True, text=True)
            base = before.read_bytes()
            rewritten, count = fold(base)
            after.write_bytes(rewritten)
            for path in (before, after):
                subprocess.run(["spirv-val", "--target-env", "vulkan1.3", path], check=True,
                               capture_output=True, text=True)
            self.assertEqual(fold(rewritten), (rewritten, 0))
            return base, rewritten, count, subprocess.check_output(["spirv-dis", after], text=True)

    def test_batches_atomic_adds_preserving_barriers(self):
        before, after, count, _ = self._rewrite(assembly())
        self.assertEqual(count, SITES - 1)
        a, b = function_ops(before), function_ops(after)
        self.assertEqual((a["atomic_adds"], b["atomic_adds"]), (12, 1))
        self.assertEqual((a["barriers"], b["barriers"]), (2, 2))
        self.assertEqual(a["function_ops"] - b["function_ops"], 5)

    def test_constants_wrap_in_32_bits(self):
        source = assembly().replace("%one = OpConstant %uint 1", "%one = OpConstant %uint 4294967295")
        _, _, count, text = self._rewrite(source)
        self.assertEqual(count, SITES - 1)
        self.assertRegex(text, r"OpConstant %uint 4294967290\b")

    def test_observed_value_or_used_atomic_result_blocks_the_batch(self):
        source = assembly()
        for use in ("%seen = OpLoad %uint %acc", "%seen = OpCopyObject %uint %unused0",
                    "%seen = OpAtomicLoad %uint %acc %scope %zero", "OpStore %acc %one"):
            with self.subTest(use=use):
                before, after, count, _ = self._rewrite(source.replace("%unused1 =", use + "\n%unused1 =", 1))
                self.assertEqual(count, 0)
                self.assertEqual(before, after)

    def test_alias_escape_blocks_batching(self):
        source = assembly().replace("%unused0 =", "%alias = OpCopyObject %wgword %acc\n%unused0 =", 1)
        source = source.replace("OpAtomicIAdd %uint %acc", "OpAtomicIAdd %uint %alias", 1)
        before, after, count, _ = self._rewrite(source)
        self.assertEqual(count, 0)
        self.assertEqual(before, after)

    def test_ordered_atomic_is_not_batched_with_relaxed_adds(self):
        source = assembly().replace("%unused4 = OpAtomicIAdd %uint %acc %scope %zero",
                                    "%unused4 = OpAtomicIAdd %uint %acc %scope %acqrel")
        before, after, count, _ = self._rewrite(source)
        self.assertEqual(count, 0)
        self.assertEqual(before, after)

    def test_requires_two_correct_barriers_in_same_block(self):
        source = assembly()
        for altered in (
            source.replace("OpControlBarrier %scope %scope %acqrel\n", "", 1),
            source.replace("OpControlBarrier %scope %scope %acqrel\nOpSelectionMerge", "OpSelectionMerge"),
            source.replace("%acqrel = OpConstant %uint 264", "%acqrel = OpConstant %uint 0"),
            source.replace("%unused6 =", "OpBranch %next\n%next = OpLabel\n%unused6 ="),
        ):
            before, after, count, _ = self._rewrite(altered)
            self.assertEqual(count, 0)
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
