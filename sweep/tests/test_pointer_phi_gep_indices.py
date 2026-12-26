"""Constant and dynamic indices in a pointer-phi chain obey LLVM GEP arithmetic."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PASS = Path(__file__).resolve().parents[1] / "pointer_phi_to_index.py"


def gep_chain(prefix, base, indices):
    lines = []
    for i, (ty, index) in enumerate(indices):
        dst = f"%{prefix}{i}"
        lines.append(f"  {dst} = getelementptr {ty}, ptr addrspace(1) {base}, {index}\n")
        base = dst
    return "".join(lines), base


def loop(entry, advance, *, bits=64, args=""):
    # Even on a 64-bit pointer representation, p1 can limit offsets to 32 bits.
    # The plain GEPs compute addresses without dereferencing them.
    start, initial = gep_chain("start", "null", entry)
    step, backedge = gep_chain("adv", "%p", advance)
    return f'''target datalayout = "e-p:64:64-p1:64:64:64:{bits}"

define i64 @walk({args}) {{
entry:
{start}  br label %loop

loop:
  %p = phi ptr addrspace(1) [ {initial}, %entry ], [ {backedge}, %loop ]
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
{step}  %next = add i32 %i, 1
  %again = icmp ult i32 %next, 2
  br i1 %again, label %loop, label %exit

exit:
  %addr = ptrtoint ptr addrspace(1) %p to i64
  ret i64 %addr
}}
'''


def lower(source):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "kernel.ll"
        path.write_text(source)
        subprocess.run([sys.executable, str(PASS), str(path)], check=True, capture_output=True,
                       text=True, timeout=15)
        return path.read_text()


class PointerPhiGEPIndices(unittest.TestCase):
    def assert_offsets(self, source, offset, step, *, bits=64):
        out = lower(source)
        self.assertNotIn("phi ptr", out)
        self.assertIn(f"%m2v.p.idx = phi i{bits} [ {offset}, %entry ], [ %m2v.p.next, %loop ]\n", out)
        self.assertIn(f"%m2v.p.next = add i{bits} %m2v.p.idx, {step}\n", out)
        self.assertIn(f"getelementptr i8, ptr addrspace(1) null, i{bits} %m2v.p.idx\n", out)

    def test_narrow_decimal_constants_are_signed_before_scaling(self):
        for index in ("i8 255", "i8 -1"):
            with self.subTest(index=index):
                self.assert_offsets(loop([("i16", index)], [("i16", "i8 4")]), -2, 8)
                self.assert_offsets(loop([("i16", "i8 5")], [("i16", index)]), 10, -2)

    def test_boolean_constants_and_mixed_widths_in_both_chains(self):
        source = loop([("i16", "i1 true"), ("i8", "i32 5")],
                      [("i16", "i1 false"), ("i32", "i8 2"), ("i8", "i16 65535")])
        self.assert_offsets(source, 3, 7)

    def test_wide_constants_truncate_to_the_address_space_index_width(self):
        # The pointer representation is 64 bits but these GEP indices wrap at 32.
        self.assert_offsets(loop([("i16", "i64 4294967297")], [("i32", "i64 4294967295")],
                                 bits=32), 2, -4, bits=32)
        self.assert_offsets(loop([("i16", "i128 18446744073709551617")],
                                 [("i32", "i128 18446744073709551615")]), 2, -4)

    def test_scaled_constants_and_chain_sums_wrap_in_the_byte_index(self):
        source = loop([("i32", "i32 1073741824")], [("i8", "i32 2147483647"), ("i8", "i32 1")],
                      bits=32)
        self.assert_offsets(source, 0, -2147483648, bits=32)

    def test_dynamic_entry_still_casts_and_combines_with_constant_offsets(self):
        source = loop([("i8", "i8 255"), ("[2147483649 x i8]", "i64 %row")],
                      [("i8", "i16 2")], bits=32, args="i64 %row")
        out = lower(source)
        self.assertNotIn("phi ptr", out)
        self.assertIn("%m2v.p.off.c = trunc i64 %row to i32\n", out)
        self.assertIn("%m2v.p.off = mul i32 %m2v.p.off.c, -2147483647\n", out)
        self.assertIn("%m2v.p.off0 = add i32 %m2v.p.off, -1\n", out)
        self.assertIn("%m2v.p.idx = phi i32 [ %m2v.p.off0, %entry ], [ %m2v.p.next, %loop ]\n", out)
        self.assertIn("%m2v.p.next = add i32 %m2v.p.idx, 2\n", out)

    def test_other_index_operands_leave_the_phi_unchanged(self):
        for source in (loop([("i8", "i64 poison")], [("i8", "i64 1")]),
                       loop([("i8", "i64 1")], [("i8", "i64 undef")])):
            with self.subTest(source=source):
                self.assertEqual(lower(source), source)

    def test_llvm_agrees_on_the_second_iteration_address(self):
        opt = shutil.which(os.environ.get("OPT") or "opt")
        if not opt:
            if os.environ.get("M2V_REQUIRE_E2E"):
                self.fail("opt not found and M2V_REQUIRE_E2E is set (set OPT)")
            self.skipTest("opt not found (set OPT or add it to PATH)")
        for entry, advance, address in (("i8 255", "i8 4", 6), ("i8 5", "i8 255", 8)):
            source = loop([("i16", entry)], [("i16", advance)])
            for stage, ir in (("original", source), ("lowered", lower(source))):
                with self.subTest(entry=entry, advance=advance, stage=stage):
                    optimized = subprocess.run([opt, "-O2", "-S", "-o", "-", "-"], input=ir, check=True,
                                               capture_output=True, text=True, timeout=30).stdout
                    self.assertRegex(optimized, rf"\bret i64 {address}\b")


if __name__ == "__main__":
    unittest.main()
