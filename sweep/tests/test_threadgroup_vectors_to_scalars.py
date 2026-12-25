"""threadgroup_vectors_to_scalars: the rewrite, and the promise that a
module the pass cannot read stays byte-for-byte as it arrived."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from sweep import threadgroup_vectors_to_scalars as tgs


BASE = '''%"struct.metal::bfloat4" = type { half, half, half, half }
@tg = internal addrspace(3) global [4 x %"struct.metal::bfloat4"]
define void @k(i32 %i) {
  %p = getelementptr %"struct.metal::bfloat4", ptr addrspace(3) @tg, i32 %i
  ret void
}
'''


class ThreadgroupVectorsToScalars(unittest.TestCase):
    def test_vector_array_and_geps_are_rewritten(self):
        text = BASE.replace("  ret void",
                            '  %q = getelementptr %"struct.metal::bfloat4", '
                            "ptr addrspace(3) @tg, i32 3, i32 2\n  ret void")
        new, count = tgs.rewrite(text)
        self.assertEqual(count, 1)
        self.assertIn("[16 x half]", new)
        self.assertIn("mul i32 %i, 4", new)
        self.assertIn("i32 14", new)
        self.assertNotIn('struct.metal::bfloat4", ptr addrspace(3)', new)

    def test_an_unread_use_leaves_the_module_byte_for_byte(self):
        # a whole-struct store the pass does not read: rewrite_struct rewrites
        # the declaration and the GEP first and only refuses at its final
        # left-in-threadgroup-memory scan, so the old code returned a
        # half-rewritten module (scalar variable, old-typed store) instead of
        # the promised untouched original
        text = BASE.replace("  ret void",
                            '  store %"struct.metal::bfloat4" zeroinitializer, '
                            "ptr addrspace(3) @tg\n  ret void")
        new, count = tgs.rewrite(text)
        self.assertEqual(new, text)
        self.assertEqual(count, 0)

    def test_names_this_pass_gives_bail_the_whole_module(self):
        text = BASE.replace("%p = ", "%v.scalar = mul i32 %i, 4\n  %p = ")
        new, count = tgs.rewrite(text)
        self.assertEqual(new, text)
        self.assertEqual(count, 0)


if __name__ == "__main__":
    unittest.main()
