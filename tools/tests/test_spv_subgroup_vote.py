"""Exact SPIR-V triggers and non-matches for subgroup count-to-vote."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "sweep")]
from subgroup_vote_abba import SITES, assembly  # noqa: E402
from spv_subgroup_vote import _fold_counts, optimize  # noqa: E402


@unittest.skipUnless(all(shutil.which(tool) for tool in ("spirv-as", "spirv-val", "spirv-dis")),
                     "requires SPIRV-Tools")
class TestSubgroupVote(unittest.TestCase):
    def _rewrite(self, source, *, packed=False):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            src, before, after = (root / name for name in ("in.spvasm", "before.spv", "after.spv"))
            src.write_text(source, encoding="utf-8")
            subprocess.run(["spirv-as", "--target-env", "vulkan1.3", src, "-o", before], check=True,
                           capture_output=True, text=True)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.3", before], check=True,
                           capture_output=True, text=True)
            base = before.read_bytes()
            if packed:
                optimized, folded, coalesced = optimize(base)
                count = (folded, coalesced)
            else:
                optimized, count = _fold_counts(base)
            after.write_bytes(optimized)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.3", after], check=True,
                           capture_output=True, text=True)
            text = subprocess.check_output(["spirv-dis", after], text=True)
            # Idempotent on each mode. The direct count matcher is also
            # checked separately so packing cannot hide a missed trigger.
            if packed:
                self.assertEqual(optimize(optimized), (optimized, 0, 0))
            else:
                self.assertEqual(_fold_counts(optimized), (optimized, 0))
            return base, optimized, count, text

    def test_fold_full_ballot_and_integer_reductions(self):
        _, _, count, text = self._rewrite(assembly())
        self.assertEqual(count, SITES)
        self.assertEqual(text.count("OpGroupNonUniformAny"), SITES + 1)
        self.assertEqual(text.count("OpLogicalNot"), SITES // 4)
        self.assertNotIn("OpGroupNonUniformBallot ", text)
        self.assertNotIn("OpGroupNonUniformBallotBitCount", text)
        self.assertNotIn("OpGroupNonUniformIAdd", text)
        self.assertEqual(text.count("OpStore"), 2)

    def test_pack_shared_word_bit_tests(self):
        _, _, (folded, coalesced), text = self._rewrite(assembly(), packed=True)
        self.assertEqual(folded, coalesced + 1)
        self.assertGreaterEqual(coalesced, SITES - 3)
        self.assertEqual(text.count("OpGroupNonUniformBitwiseOr"), 1)
        self.assertEqual(text.count("OpGroupNonUniformAny"), 1)
        self.assertEqual(text.count("OpGroupNonUniformBallotBitCount") + text.count("OpGroupNonUniformIAdd"),
                         SITES - folded)
        self.assertEqual(text.count("OpStore"), 2)

    def test_pack_separates_words_and_unknown_instructions(self):
        source = assembly().replace("%value = OpLoad %uint %src",
                                    "%value = OpLoad %uint %src\n%other = OpBitwiseOr %uint %value %c1")
        for i in range(SITES // 2, SITES):
            source = source.replace(f"%shift{i} = OpShiftRightLogical %uint %value",
                                    f"%shift{i} = OpShiftRightLogical %uint %other")
        source = source.replace("%shift4 =", "%marker = OpCopyObject %uint %value\n%shift4 =")
        _, _, (_, coalesced), text = self._rewrite(source, packed=True)
        self.assertGreater(coalesced, 0)
        self.assertEqual(text.count("OpGroupNonUniformBitwiseOr"), 3)

    def test_unsigned_nonzero_variants_and_reverse_equality(self):
        source = assembly().replace("OpINotEqual %bool %count0 %c0", "OpUGreaterThan %bool %count0 %c0")
        source = source.replace("OpINotEqual %bool %count1 %c0", "OpULessThan %bool %c0 %count1")
        source = source.replace("OpIEqual %bool %count2 %c0", "OpIEqual %bool %c0 %count2")
        self.assertEqual(self._rewrite(source)[2], SITES)

    def test_preserve_counts_and_ballots_with_other_uses(self):
        source = assembly().replace("%vote0 =", "%also_count = OpCopyObject %uint %count0\n%vote0 =")
        source = source.replace("%count4 =", "%also_ballot = OpCopyObject %uvec4 %ballot4\n%count4 =")
        _, _, count, text = self._rewrite(source)
        self.assertEqual(count, SITES - 2)
        self.assertEqual(text.count("OpGroupNonUniformBallotBitCount"), 2)

    def test_do_not_discard_names_or_cross_block_collectives(self):
        source = assembly().replace("OpDecorate %gid", 'OpName %count1 "reportedCount"\nOpDecorate %gid', 1)
        source = source.replace("%vote0 =", "OpBranch %later\n%later = OpLabel\n%vote0 =")
        source = source.replace(f"%acc{SITES} %run", f"%acc{SITES} %later")
        _, _, count, text = self._rewrite(source)
        # Debug IDs can shift later IDs onto integer literals. Such extra
        # conservative misses do not affect either protected instruction.
        self.assertGreater(count, 0)
        self.assertLessEqual(count, SITES - 2)
        self.assertIn('"reportedCount"', text)
        self.assertRegex(text, r"%reportedCount\s*= OpGroupNonUniformIAdd")
        self.assertIn("OpGroupNonUniformBallotBitCount", text)

    def test_non_reduce_non_boolean_count_and_nonzero_threshold(self):
        source = assembly().replace("Reduce %ballot0", "InclusiveScan %ballot0")
        source = source.replace("%pred1 %c1 %c0", "%pred1 %c2 %c0")
        source = source.replace("%count2 %c0", "%count2 %c1")
        _, _, count, text = self._rewrite(source)
        self.assertEqual(count, SITES - 3)
        self.assertIn("InclusiveScan", text)
        self.assertIn("OpGroupNonUniformIAdd", text)

    def test_isolated_count_queries_keep_the_original_form(self):
        source = assembly()
        for i in range(SITES):
            source = source.replace(f"%shift{i} = OpShiftRightLogical %uint %value %c{i}",
                                    f"%word{i} = OpBitwiseOr %uint %value %c{i}\n"
                                    f"%shift{i} = OpShiftRightLogical %uint %word{i} %c{i}")
        base, optimized, counts, _ = self._rewrite(source, packed=True)
        self.assertEqual(counts, (0, 0))
        self.assertEqual(optimized, base)

    def test_never_introduces_vote_capability(self):
        source = assembly().replace("OpCapability GroupNonUniformVote\n", "")
        source = source.replace("OpGroupNonUniformAny %bool %c3 %baseline_pred",
                                "OpINotEqual %bool %last %c0")
        base, optimized, count, _ = self._rewrite(source)
        self.assertEqual(count, 0)
        self.assertEqual(optimized, base)


if __name__ == "__main__":
    unittest.main()
