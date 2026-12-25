"""The single-member-struct flattening pass must refuse whenever the struct shape is still needed."""
import importlib.util
import pathlib
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("flatten", HERE.parent / "flatten_single_member_structs.py")
flatten = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flatten)

MOD = """\
{def_}
define spir_kernel void @k(ptr %out) {{
  %p = alloca [4 x {name}], align 8
  %g = getelementptr [4 x {name}], ptr %p, i64 0, i64 2{extra}
  store <2 x i16> zeroinitializer, ptr %g, align 8
  ret void
}}
"""


def run_pass(name, extra):
    """The module text after the pass, with `name` as the candidate struct's spelling."""
    def_ = f'{name} = type {{ <2 x i16> }}'
    with tempfile.NamedTemporaryFile("w", suffix=".ll", delete=False) as f:
        f.write(MOD.format(def_=def_, name=name, extra=extra))
        path = pathlib.Path(f.name)
    import sys
    argv, sys.argv = sys.argv, ["flatten", str(path)]
    try:
        flatten.main()
    finally:
        sys.argv = argv
    return path.read_text()


class StructShapeGuardTest(unittest.TestCase):
    def test_member_walk_gep_refuses(self):
        # A GEP with a third index walks the former struct member; flattening
        # would leave an index into the bare vector. Dead regexes let this
        # through on both plain and comma-carrying quoted names.
        for name in ('%s.v', '%"struct.metal::pair<float, float>"',
                     '%"struct.metal::simdgroup_matrix"'):
            with self.subTest(name=name):
                self.assertIn("type { <2 x i16> }", run_pass(name, ", i32 0"))

    def test_quoted_semicolon_name_member_walk_refuses(self):
        # `%"a;b"` is a legal identifier: the comment strip used to cut the
        # line at the quote's semicolon, the surviving half no longer matched
        # the type token, and the member-walk guard never saw the use - the
        # pass flattened the type out from under a live struct walk.
        self.assertIn("type { <2 x i16> }", run_pass('%"a;b"', ", i32 0"))

    def test_plain_index_gep_still_flattens(self):
        for name in ('%s.v', '%"struct.metal::pair<float, float>"'):
            with self.subTest(name=name):
                self.assertIn("type <2 x i16>", run_pass(name, ""))

    def test_direct_struct_gep_refuses(self):
        self.assertTrue(flatten.needs_struct_shape(
            "s.v", "  %g = getelementptr %s.v, ptr %p, i64 0, i32 0"))

    def test_nested_array_member_walk_refuses(self):
        # [M x [N x %s]] hides the struct inside a second array: the flat
        # [N x %s] element-type fullmatch never fired, so a trailing i32 0
        # member walk survived flattening and left an index into the bare
        # vector — LLVM accepts that index, but it is exactly the unaccounted
        # shape the pass refuses to hand clspv.
        body = "  %g = getelementptr [2 x [4 x %s.v]], ptr %p, i64 0, i32 1, i32 %d, i32 0"
        self.assertTrue(flatten.needs_struct_shape("s.v", body))

    def test_struct_field_member_walk_refuses(self):
        # { %s, i32 } carries the candidate as a member; the last i32 0
        # walks into the former struct's own member.
        body = "  %g = getelementptr { %s.v, i32 }, ptr %p, i64 0, i32 0, i32 0"
        self.assertTrue(flatten.needs_struct_shape("s.v", body))

    def test_trailing_struct_member_walk_refuses(self):
        # { i32, %s } hides the candidate behind an inner comma: operand
        # splitting cut the source type there, so the name was never seen
        # and the walk was not refused.
        body = "  %g = getelementptr { i32, %s.v }, ptr %p, i64 0, i32 1, i32 0"
        self.assertTrue(flatten.needs_struct_shape("s.v", body))

    def test_array_of_struct_member_walk_refuses(self):
        # [4 x { i32, %s }]: pointer step + array select + struct select reach
        # the candidate; the fourth index walks into it.
        body = "  %g = getelementptr [4 x { i32, %s.v }], ptr %p, i64 0, i32 1, i32 1, i32 0"
        self.assertTrue(flatten.needs_struct_shape("s.v", body))
        # ...while the select that lands on the candidate itself is allowed.
        body = "  %g = getelementptr [4 x { i32, %s.v }], ptr %p, i64 0, i32 1, i32 1"
        self.assertFalse(flatten.needs_struct_shape("s.v", body))

    def test_closed_sibling_bracket_does_not_inflate_depth(self):
        # { [4 x i32], %s } has one enclosing level at the candidate — the
        # sibling's [ ] pair is closed before the name appears. A three-index
        # walk into the member must still refuse.
        body = "  %g = getelementptr { [4 x i32], %s.v }, ptr %p, i64 0, i32 1, i32 0"
        self.assertTrue(flatten.needs_struct_shape("s.v", body))
        body = "  %g = getelementptr { [4 x i32], %s.v }, ptr %p, i64 0, i32 1"
        self.assertFalse(flatten.needs_struct_shape("s.v", body))

    def test_shallowest_occurrence_sets_the_bound(self):
        # { [2 x %s], %s } carries the name twice: deeper inside the array
        # member, shallower as a direct member. The walk past the shallow
        # occurrence must refuse — the first match must not set the bound.
        body = "  %g = getelementptr { [2 x %s.v], %s.v }, ptr %p, i64 0, i32 1, i32 0"
        self.assertTrue(flatten.needs_struct_shape("s.v", body))
        body = "  %g = getelementptr { [2 x %s.v], %s.v }, ptr %p, i64 0, i32 1"
        self.assertFalse(flatten.needs_struct_shape("s.v", body))

    def test_nested_element_index_is_allowed(self):
        # Pointer step + one select per array level lands on the element:
        # this is the dynamic-index case the pass exists to flatten, not a
        # member walk.
        body = "  %g = getelementptr [2 x [4 x %s.v]], ptr %p, i64 0, i32 1, i32 %d"
        self.assertFalse(flatten.needs_struct_shape("s.v", body))

    def test_nested_outer_index_only_is_allowed(self):
        body = "  %g = getelementptr [2 x [4 x %s.v]], ptr %p, i64 0, i32 1"
        self.assertFalse(flatten.needs_struct_shape("s.v", body))

    def test_operands_respects_quoted_commas(self):
        parts = flatten.operands(
            '[4 x %"struct.metal::pair<float, float>"], ptr %p, i64 0, i64 2, i32 0')
        self.assertEqual(len(parts), 5)
        self.assertEqual(parts[0].strip(), '[4 x %"struct.metal::pair<float, float>"]')

    def test_operands_respects_commas_inside_type_delimiters(self):
        parts = flatten.operands('{ i32, %s.v }, ptr %p, i64 0, i32 1, i32 0')
        self.assertEqual(parts[0].strip(), '{ i32, %s.v }')
        self.assertEqual(len(parts), 5)
        parts = flatten.operands('[4 x { i32, %s.v }], ptr %p, i64 0, i32 1')
        self.assertEqual(parts[0].strip(), '[4 x { i32, %s.v }]')
        self.assertEqual(len(parts), 4)


if __name__ == "__main__":
    unittest.main()
