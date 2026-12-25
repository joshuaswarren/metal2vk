"""psb_ptr_to_int byte-GEP offsets must honour struct member alignment."""
import importlib.util
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("psb", HERE.parent / "psb_ptr_to_int.py")
psb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(psb)


class StructMemberOffsetTest(unittest.TestCase):
    """A GEP member index into a struct becomes a constant byte offset. That
    offset must be the member's real position — aligned to the member's own
    alignment after the previous member's end — or the flattened byte GEP
    reads the wrong bytes of a pointer-member struct, which is exactly the
    kind this pass exists to rewrite (a wrong offset is a valid module that
    reads the wrong address, not a loud failure)."""

    def test_member_after_smaller_aligned_member(self):
        # {i32, i8, ptr}: the pointer sits at byte 8, not at byte 5 (the raw
        # end of the i8). Before the fix the offset walk never applied the
        # member's own alignment, so the byte GEP read bytes 5..12 — the i8,
        # padding, and the pointer's low three bytes.
        types = {"S": "{i32, i8, ptr addrspace(1)}"}
        self.assertEqual(
            psb.gep_offset("%S", [("i64", "0"), ("i32", "2")], types),
            (8, []))

    def test_pointer_after_single_byte_member(self):
        types = {"T": "{i8, ptr addrspace(1)}"}
        self.assertEqual(
            psb.gep_offset("%T", [("i64", "0"), ("i32", "1")], types),
            (8, []))

    def test_first_member_and_uniform_struct_stay(self):
        types = {"U": "{ptr addrspace(1), i8}",
                 "V": "{ptr addrspace(1), ptr addrspace(1)}"}
        self.assertEqual(
            psb.gep_offset("%U", [("i64", "0"), ("i32", "0")], types),
            (0, []))
        self.assertEqual(
            psb.gep_offset("%U", [("i64", "0"), ("i32", "1")], types),
            (8, []))
        self.assertEqual(
            psb.gep_offset("%V", [("i64", "0"), ("i32", "1")], types),
            (8, []))

class LayoutTest(unittest.TestCase):
    def test_odd_width_integers_align_to_the_next_power_of_two(self):
        # An LLVM alignment is a power of two: i24 packs 3-byte values at
        # 4-byte alignment, i48 6-byte values at 8 — not 3 and 6.
        self.assertEqual(psb.layout("i24", {}), (3, 4))
        self.assertEqual(psb.layout("i48", {}), (6, 8))
        self.assertEqual(psb.layout("i64", {}), (8, 8))
        self.assertIsNone(psb.layout("i23", {}))

    def test_array_stride_uses_the_element_alignment(self):
        self.assertEqual(psb.layout("[4 x i24]", {}), (16, 4))


class GepBoundTest(unittest.TestCase):
    TYPES = {"Row": "{ i8, ptr addrspace(1), i32 }"}

    def test_member_index_past_the_struct_declines(self):
        # members[9] must decline, not raise IndexError mid-pass.
        self.assertIsNone(
            psb.gep_offset("%Row", [("i64", "0"), ("i32", "9")], self.TYPES))


if __name__ == "__main__":
    unittest.main()


class IndexWidthTest(unittest.TestCase):
    """GEP index operands are signed at their own width and ride at the
    pointer's i64 index width after scaling. Before the fix the pass read
    every literal as unsigned (an `i8 255` or `i64 18446744073709551615`
    — both legal spellings of -1 — stepped FORWARD) and spelled a wider
    operand as `sext i128 to i64`, which is malformed: sext must widen."""

    def test_unsigned_spelled_literal_is_signed_at_its_width(self):
        # i8 255 == -1: stepping back one i32 is byte offset -4, not +1020.
        self.assertEqual(
            psb.gep_offset("[8 x i32]", [("i64", "0"), ("i8", "255")], {}),
            (-4, []))

    def test_i64_literal_at_unsigned_edge_is_minus_one(self):
        self.assertEqual(
            psb.gep_offset("[8 x i32]", [("i64", "0"), ("i64", "18446744073709551615")], {}),
            (-4, []))

    def test_literal_beyond_its_index_type_declines(self):
        self.assertIsNone(
            psb.gep_offset("[8 x i32]", [("i64", "0"), ("i8", "256")], {}))

    def test_accumulated_offset_wraps_to_signed(self):
        # i64 4611686018427387904 * 8 = 2^65: the byte offset wraps mod 2^64
        # to 0 instead of spelling an out-of-range i64 literal.
        self.assertEqual(
            psb.gep_offset("[8 x i32]", [("i64", "0"), ("i64", "4611686018427387904")], {}),
            (0, []))

    def test_wider_dynamic_index_truncates_to_i64(self):
        line = ("  %g = getelementptr [4 x ptr addrspace(1)], "
                "ptr addrspace(1) %base, i32 0, i128 %big\n")
        out, changed = psb.flatten_geps([line], {})
        text = "".join(out)
        self.assertEqual(changed, 1)
        self.assertIn("= trunc i128 %big to i64", text)
        self.assertNotIn("sext i128", text)
        self.assertIn("getelementptr i8, ptr addrspace(1) %base, i64", text)

    def test_narrower_and_i64_indices_unchanged(self):
        line = ("  %g = getelementptr [4 x ptr addrspace(1)], "
                "ptr addrspace(1) %base, i32 0, i32 %i\n")
        out, _ = psb.flatten_geps([line], {})
        self.assertIn("= sext i32 %i to i64", "".join(out))
        line64 = ("  %h = getelementptr [4 x ptr addrspace(1)], "
                  "ptr addrspace(1) %base, i32 0, i64 %i\n")
        out64, _ = psb.flatten_geps([line64], {})
        text = "".join(out64)
        self.assertIn("= mul i64 %i, 8", text)
        self.assertNotIn("trunc", text)

    def test_oversized_stride_spells_signed(self):
        # [2**60 x ptr] whole-object stride is 2**63: the mul literal must
        # spell -2**63 signed, not an out-of-range unsigned one.
        line = ("  %g = getelementptr [1152921504606846976 x ptr addrspace(1)], "
                "ptr addrspace(1) %base, i64 %i\n")
        out, changed = psb.flatten_geps([line], {})
        self.assertIn("mul i64 %i, -9223372036854775808", "".join(out))
