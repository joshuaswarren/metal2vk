"""sweep/pointer_phi_to_index.py carries the byte index at the pointer's index width.

The rewrite used to keep the spelled GEP index type for the byte index, so a spir64
module's i32-indexed stride loop got an i32 accumulator: LLVM sign-extends each index
to the pointer width before scaling it, so the original pointer arithmetic addressed
past 2**31 bytes while the rewritten `mul i32`/`add i32` wrapped negative and folded
back under the base (a stride-256 loop over a >2 GiB weight table drifts at ~4.2M
iterations). The index width now comes from the module datalayout: i64 on 64-bit
pointer layouts, i32 on 32-bit; a narrower dynamic entry index is sign-extended
into it.
"""
import importlib.util
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pointer_phi_to_index", HERE.parent / "pointer_phi_to_index.py")
pass_ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pass_)

LOOP = """define spir_kernel void @walk(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %n) {
entry:
  %s = getelementptr inbounds i16, ptr addrspace(1) %x, i32 1
  br label %loop

loop:
  %p = phi ptr addrspace(1) [ %next, %loop ], [ %s, %entry ]
  %k = phi i32 [ 0, %entry ], [ %k.next, %loop ]
  %v = load i16, ptr addrspace(1) %p, align 2
  store i16 %v, ptr addrspace(1) %out, align 2
  %next = getelementptr inbounds i16, ptr addrspace(1) %p, i32 256
  %k.next = add i32 %k, 1
  %again = icmp ult i32 %k.next, %n
  br i1 %again, label %loop, label %done

done:
  ret void
}
"""

DYN = """define spir_kernel void @rowwalk(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %row, i32 %n) {
entry:
  %s = getelementptr inbounds i16, ptr addrspace(1) %x, i32 %row
  br label %loop

loop:
  %p = phi ptr addrspace(1) [ %next, %loop ], [ %s, %entry ]
  %k = phi i32 [ 0, %entry ], [ %k.next, %loop ]
  %v = load i16, ptr addrspace(1) %p, align 2
  store i16 %v, ptr addrspace(1) %out, align 2
  %next = getelementptr inbounds i16, ptr addrspace(1) %p, i32 4
  %k.next = add i32 %k, 1
  %again = icmp ult i32 %k.next, %n
  br i1 %again, label %loop, label %done

done:
  ret void
}
"""


def rewrite(text, bits):
    count = [0]
    return pass_.rewrite_function(text, count, bits), count[0]


class ByteIndexWidth(unittest.TestCase):
    def test_a_64_bit_layout_indexes_bytes_in_i64(self):
        out, count = rewrite(LOOP, 64)
        self.assertEqual(count, 1)
        self.assertNotIn("phi ptr", out)
        self.assertIn(" = phi i64 [ 2, %entry ], [ %m2v.", out)
        self.assertRegex(out, r"add i64 %m2v\.[\w.]+\.idx, 512\n")
        self.assertIn("getelementptr inbounds i8, ptr addrspace(1) %x, i64 %m2v.", out)

    def test_a_32_bit_layout_keeps_the_i32_index(self):
        out, count = rewrite(LOOP, 32)
        self.assertEqual(count, 1)
        self.assertIn(" = phi i32 [ 2, %entry ], [ %m2v.", out)
        self.assertRegex(out, r"add i32 %m2v\.[\w.]+\.idx, 512\n")

    def test_a_dynamic_entry_index_is_sign_extended_into_the_index_width(self):
        # mul i32 %row, 2 wraps at %row = 2**30; the original GEP scaled the
        # sign-extended index in the full pointer width
        out, count = rewrite(DYN, 64)
        self.assertEqual(count, 1)
        self.assertRegex(out, r"%m2v\.[\w.]+\.off\.c = sext i32 %row to i64\n")
        self.assertRegex(out, r"%m2v\.[\w.]+\.off = mul i64 %m2v\.[\w.]+\.off\.c, 2\n")

    def test_the_index_width_comes_from_the_datalayout(self):
        self.assertEqual(pass_.pointer_index_bits('target datalayout = "e-p:64:64-G1"\n'), 64)
        self.assertEqual(pass_.pointer_index_bits('target datalayout = "e-p:32:32-i64:64"\n'), 32)
        self.assertEqual(pass_.pointer_index_bits('target datalayout = "e-p:64:64:64:32"\n'), 32)
        self.assertIsNone(pass_.pointer_index_bits("no datalayout at all\n"))


if __name__ == "__main__":
    unittest.main()
