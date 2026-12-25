"""psb_ptr_to_int byte-GEP offsets must honour struct member alignment, and a
member index outside the struct declines the GEP instead of crashing."""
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

    def test_dynamic_member_index_still_declines(self):
        types = {"S": "{i32, i8, ptr addrspace(1)}"}
        self.assertIsNone(
            psb.gep_offset("%S", [("i64", "0"), ("i32", "%j")], types))


class GepBoundTest(unittest.TestCase):
    TYPES = {"Row": "{ i8, ptr addrspace(1), i32 }"}

    def test_member_index_past_the_struct_declines(self):
        # members[9] must decline, not raise IndexError mid-pass.
        self.assertIsNone(
            psb.gep_offset("%Row", [("i64", "0"), ("i32", "9")], self.TYPES))


if __name__ == "__main__":
    unittest.main()
