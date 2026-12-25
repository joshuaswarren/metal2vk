"""psb_ptr_to_int's byte-GEP layout must match LLVM's datalayout.

Two readings diverged from clang's own offsets: a vector's store size is
padded to a power-of-two element count (<3 x i32> allocates 16 bytes, not
12 - the float3/half3 members Metal structs are full of) and its alignment
is that padded size, and an odd integer width rides at the alignment of the
smallest listed integer kind >= it, or the largest if no width is large
enough (for default SPIR64, i24 uses i32's 4 bytes and i96 uses i64's 8).
Incorrect size and alignment can make the flattened byte GEPs silently
address the wrong bytes.
"""
import importlib.util
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("psb_ptr_to_int", HERE.parent / "psb_ptr_to_int.py")
psb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(psb)


class Layout(unittest.TestCase):
    def test_a_three_element_vector_is_padded_to_four(self):
        self.assertEqual(psb.layout("<3 x i32>", {}), (16, 16))
        self.assertEqual(psb.layout("<3 x float>", {}), (16, 16))
        self.assertEqual(psb.layout("<3 x i16>", {}), (8, 8))
        self.assertEqual(psb.layout("<3 x i8>", {}), (4, 4))

    def test_a_power_of_two_vector_aligns_to_its_size(self):
        self.assertEqual(psb.layout("<4 x i32>", {}), (16, 16))
        self.assertEqual(psb.layout("<2 x i64>", {}), (16, 16))
        self.assertEqual(psb.layout("<4 x i8>", {}), (4, 4))

    def test_an_odd_integer_width_rides_at_the_next_integer_alignment(self):
        self.assertEqual(psb.layout("i24", {}), (3, 4))
        self.assertEqual(psb.layout("i40", {}), (5, 8))
        self.assertEqual(psb.layout("i48", {}), (6, 8))
        self.assertEqual(psb.layout("i96", {}), (12, 8))
        self.assertEqual(psb.layout("i128", {}), (16, 8))
        self.assertEqual(psb.layout("i256", {}), (32, 8))


class Offsets(unittest.TestCase):
    def test_an_array_of_vec3_strides_by_the_padded_size(self):
        # clang places element 2 of [4 x <3 x float>] at byte 128, not 96
        self.assertEqual(psb.gep_offset("[4 x <3 x float>]", [("i64", "2")], {}), (128, []))

    def test_a_member_after_a_vec3_starts_on_the_padded_bound(self):
        # { <3 x i8>, i32 }: the vector allocates 4 bytes, so the i32 is at 4
        # (the old (3, 1) reading put it at 3, inside the vector's tail)
        self.assertEqual(psb.gep_offset("{ <3 x i8>, i32 }", [("i64", "0"), ("i32", "1")], {}), (4, []))

    def test_a_struct_covering_a_vec3_keeps_its_padding(self):
        # { <3 x float>, i8 }: member 0 ends at 16, member 1 at 17, tail pad to 32
        self.assertEqual(psb.layout("{ <3 x float>, i8 }", {}), (32, 16))
        self.assertEqual(psb.gep_offset("{ <3 x float>, i8 }", [("i64", "1")], {}), (32, []))

    def test_an_array_of_i24_strides_by_the_aligned_element(self):
        # [8 x i24]: the element stride is align_up(3, 4) = 4, so row 1 is at 32
        self.assertEqual(psb.gep_offset("[8 x i24]", [("i64", "1")], {}), (32, []))

    def test_a_dynamic_index_scales_by_the_padded_stride(self):
        off, ssa = psb.gep_offset("[64 x <3 x i16>]", [("i64", "%i")], {})
        self.assertEqual(off, 0)
        self.assertEqual(ssa, [("%i", "i64", 512)])


if __name__ == "__main__":
    unittest.main()
