"""psb_ptr_to_int byte-offset math: iN widths align to a power of two, and a
member index outside the struct declines the GEP instead of crashing.

(The member-offset alignment step itself is PR #188's fix; these cover the
residual gaps it does not touch.)"""
import importlib.util
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("psb_int", HERE.parent / "psb_ptr_to_int.py")
psb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(psb)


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
