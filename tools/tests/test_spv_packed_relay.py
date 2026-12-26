"""Matched and untouched SPIR-V cases for packed subgroup relays."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "sweep")]
from packed_relay_abba import SITES, assembly, function_ops  # noqa: E402
from spv_packed_relay import fold  # noqa: E402


@unittest.skipUnless(all(shutil.which(x) for x in ("spirv-as", "spirv-val", "spirv-dis")),
                     "requires SPIRV-Tools")
class TestPackedRelay(unittest.TestCase):
    def _rewrite(self, source):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asm, before, after = (root / name for name in ("fixture.spvasm", "before.spv", "after.spv"))
            asm.write_text(source, encoding="utf-8")
            subprocess.run(["spirv-as", "--target-env", "vulkan1.3", asm, "-o", before], check=True,
                           capture_output=True, text=True)
            base = before.read_bytes()
            candidate, count = fold(base)
            after.write_bytes(candidate)
            for path in (before, after):
                subprocess.run(["spirv-val", "--target-env", "vulkan1.3", path], check=True,
                               capture_output=True, text=True)
            self.assertEqual(fold(candidate), (candidate, 0))
            return count, function_ops(base), function_ops(candidate)

    def test_pair_reduces_shuffles_and_function_instructions(self):
        count, before, after = self._rewrite(assembly())
        self.assertEqual(count, SITES)
        self.assertEqual(before["subgroup_shuffles"], 2 * SITES)
        self.assertEqual(after["subgroup_shuffles"], SITES)
        self.assertEqual(before["function_ops"] - after["function_ops"], SITES)

    def test_reverse_split_and_commuted_mask_are_equivalent(self):
        old = ("%mL0 = OpGroupNonUniformShuffle %u32 %scope %low0 %from0\n"
               "%mH0 = OpGroupNonUniformShuffle %u32 %scope %high0 %from0")
        source = assembly().replace(old, "\n".join(reversed(old.splitlines())))
        source = source.replace("OpBitwiseAnd %u32 %w0 %mask", "OpBitwiseAnd %u32 %mask %w0")
        self.assertEqual(self._rewrite(source)[0], SITES)

    def test_skip_different_sources_lane_selectors_and_half_sizes(self):
        source = assembly().replace("%high0 = OpShiftRightLogical %u32 %w0 %sixteen",
                                    "%high0 = OpShiftRightLogical %u32 %word %sixteen")
        source = source.replace("%high1 %from1", "%high1 %lane")
        source = source.replace("%low2 = OpBitwiseAnd %u32 %w2 %mask", "%low2 = OpBitwiseAnd %u32 %w2 %one")
        self.assertEqual(self._rewrite(source)[0], SITES - 3)

    def test_skip_shared_unpack_and_cut_at_unrecognized_operation(self):
        source = assembly().replace("%low0 %from0\n", "%low0 %from0\n%seen = OpCopyObject %u32 %low0\n")
        source = source.replace("%mH1 =", "%cut = OpCopyObject %u32 %word\n%mH1 =")
        # The inserted result IDs can collide numerically with a literal;
        # conservative extra misses are fine, but never fuse these two pairs.
        count, _, _ = self._rewrite(source)
        self.assertGreater(count, 0)
        self.assertLessEqual(count, SITES - 2)

    def test_does_not_pair_across_labels(self):
        source = assembly().replace("%mH0 =", "OpBranch %next\n%next = OpLabel\n%mH0 =")
        count, _, _ = self._rewrite(source)
        self.assertGreater(count, 0)
        self.assertLessEqual(count, SITES - 1)


if __name__ == "__main__":
    unittest.main()
