"""Fence fusion is limited to independent, straight-line Workgroup phases."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "sweep")]
from workgroup_phases_abba import BARRIER, ROUNDS, assembly, function_ops  # noqa: E402
from spv_workgroup_phases import fold  # noqa: E402


@unittest.skipUnless(all(shutil.which(p) for p in ("spirv-as", "spirv-val", "spirv-dis")),
                     "requires SPIRV-Tools")
class TestWorkgroupPhases(unittest.TestCase):
    def _rewrite(self, source):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asm, before, after = (root / name for name in ("in.spvasm", "before.spv", "after.spv"))
            asm.write_text(source, encoding="utf-8")
            subprocess.run(["spirv-as", "--target-env", "vulkan1.3", asm, "-o", before], check=True,
                           capture_output=True, text=True)
            raw = before.read_bytes()
            optimized, groups = fold(raw)
            after.write_bytes(optimized)
            for module in (before, after):
                subprocess.run(["spirv-val", "--target-env", "vulkan1.3", module], check=True,
                               capture_output=True, text=True)
            return raw, optimized, groups, subprocess.check_output(["spirv-dis", after], text=True)

    def _unchanged(self, source):
        raw, optimized, groups, _ = self._rewrite(source)
        self.assertEqual(groups, 0)
        self.assertEqual(raw, optimized)

    def test_hoists_ready_stores_at_the_first_fence(self):
        a, b, n, text = self._rewrite(assembly(1, tiles=3))
        self.assertEqual(n, 2)
        before, after = function_ops(a), function_ops(b)
        self.assertEqual(before["barriers"] - after["barriers"], 2)
        self.assertEqual(before["function_ops"] - after["function_ops"], 2)
        self.assertEqual(before["stores"], after["stores"])
        self.assertEqual(before["loads"], after["loads"])
        lines = [line.strip() for line in text.splitlines() if "OpControlBarrier" in line or "OpStore" in line]
        self.assertEqual([line.split()[0] for line in lines],
                         ["OpControlBarrier", "OpStore", "OpStore", "OpStore",
                          "OpControlBarrier", "OpControlBarrier", "OpStore"])

    def test_fuses_nonoverlapping_windows(self):
        _, _, n, _ = self._rewrite(assembly(tiles=4))
        self.assertEqual(n, 3 * ROUNDS)

    def test_leaves_two_tile_runs_unchanged(self):
        self._unchanged(assembly(tiles=2))

    def test_store_value_or_pointer_not_ready_at_earlier_fence(self):
        s = assembly(1, tiles=3)
        self._unchanged(s.replace("OpStore %write1 %v0_1", "OpStore %write1 %r0_0"))
        self._unchanged(s.replace("OpStore %write1 %v0_1", "%late = OpAccessChain %wgword %tile1 %lane\n"
                                  "OpStore %late %v0_1"))

    def test_preserves_earlier_tile_read_and_later_write_dependencies(self):
        s = assembly(1, tiles=3)
        # Conflicts are on allocations, not merely equal pointer expressions.
        self._unchanged(s.replace("OpStore %write0 %v0_0", "%old = OpLoad %uint %read1\nOpStore %write0 %v0_0"))
        self._unchanged(s.replace("%r0_1 = OpLoad %uint %read1", "%r0_1 = OpLoad %uint %read1\nOpStore %write0 %v0_1"))
        self._unchanged(s.replace("%r0_0 = OpLoad %uint %read0", "%r0_0 = OpLoad %uint %read1"))

    def test_rejects_escape_volatile_memory_and_unknown_control(self):
        s = assembly(1, tiles=3)
        self._unchanged(s.replace("OpStore %write1 %v0_1", "%alias = OpCopyObject %wgword %write1\n"
                                  "OpStore %alias %v0_1"))
        self._unchanged(s.replace("OpStore %write1 %v0_1", "OpStore %write1 %v0_1 Volatile"))
        self._unchanged(s.replace("OpStore %write1 %v0_1", "OpBranch %more\n%more = OpLabel\nOpStore %write1 %v0_1"))

    def test_requires_full_bracketing_fences(self):
        s = assembly(1, tiles=3)
        self._unchanged(s.replace(BARRIER + "\n", "", 1))
        self._unchanged(s.replace(BARRIER + "\n%dest", "%dest"))
        self._unchanged(s.replace(BARRIER + "\n%r0_0", "OpControlBarrier %scope %scope %zero\n%r0_0"))


if __name__ == "__main__":
    unittest.main()
