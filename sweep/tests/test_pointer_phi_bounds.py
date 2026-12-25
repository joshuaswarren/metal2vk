"""The byte GEP synthesized from a pointer phi must not introduce poison."""
import importlib.util
import pathlib
import unittest

PASS = pathlib.Path(__file__).resolve().parents[1] / "pointer_phi_to_index.py"
spec = importlib.util.spec_from_file_location("pointer_phi_to_index", PASS)
pass_ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pass_)

LOOP = """@storage = internal global [4 x i8] zeroinitializer

define i64 @walk(i32 %count) {{
entry:
  %start = getelementptr{entry_flag} [4 x i8], ptr @storage, i64 {entry_index}
  br label %loop

loop:
  %p = phi ptr [ %start, %entry ], [ %adv, %loop ]
  %k = phi i32 [ 0, %entry ], [ %next, %loop ]
  %adv = getelementptr{advance_flag} i8, ptr %p, i64 {step}
  %next = add i32 %k, 1
  %again = icmp ult i32 %next, %count
  br i1 %again, label %loop, label %exit

exit:
  %addr = ptrtoint ptr %p to i64
  %base = ptrtoint ptr @storage to i64
  %offset = sub i64 %addr, %base
  ret i64 %offset
}}
"""


class PointerPhiBoundsTests(unittest.TestCase):
    def assert_unflagged_byte_gep(self, *, entry_index, step, entry_flag="", advance_flag=""):
        count = [0]
        out = pass_.rewrite_function(
            LOOP.format(entry_flag=entry_flag, entry_index=entry_index,
                        advance_flag=advance_flag, step=step),
            count,
        )
        self.assertEqual(count, [1])
        self.assertNotIn("%p = phi ptr", out)
        self.assertIn(f"%m2v.p.idx = phi i64 [ {entry_index * 4}, %entry ], [ %m2v.p.next, %loop ]\n", out)
        self.assertIn(f"%m2v.p.next = add i64 %m2v.p.idx, {step}\n", out)
        self.assertIn("%m2v.p.ptr = getelementptr i8, ptr @storage, i64 %m2v.p.idx\n", out)
        self.assertIn("%addr = ptrtoint ptr %m2v.p.ptr to i64\n", out)

    def test_plain_entry_can_form_an_address_past_the_allocation(self):
        # The original returns an offset, not a dereference: +8 is defined.
        self.assert_unflagged_byte_gep(entry_index=2, step=1)

    def test_inbounds_entry_does_not_prove_plain_backedge_is_inbounds(self):
        # The initial address is valid but the backedge advances out of bounds.
        self.assert_unflagged_byte_gep(entry_flag=" inbounds", entry_index=0, step=8)

    def test_flagged_source_geps_still_lower(self):
        self.assert_unflagged_byte_gep(entry_flag=" inbounds", entry_index=0,
                                      advance_flag=" inbounds", step=1)


if __name__ == "__main__":
    unittest.main()
