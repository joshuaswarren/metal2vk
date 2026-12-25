"""sweep/pointer_phi_to_index.py steps by the size LLVM allocates for the element, padding included.

One index of a GEP over <3 x float> is 16 bytes: the vector is aligned, and so padded, to 16. The pass counted the 12 bytes
of the lanes, so a loop over `device const float3*` read every element after the first from the wrong address. The last test
asks LLVM for the same sizes and skips without opt.
"""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

PASS = pathlib.Path(__file__).resolve().parents[1] / "pointer_phi_to_index.py"
LAYOUT = "e-p:64:64-p1:64:64-i64:64"
# element type, what the datalayout adds, bytes per index
CASES = (
    ("<3 x float>", "", 16),
    ("<3 x i32>", "", 16),
    ("<3 x half>", "", 8),
    ("<3 x bfloat>", "", 8),
    ("<3 x i8>", "", 4),
    ("[2 x <3 x float>]", "", 32),
    ("<3 x float>", "-v96:32", 12),
    ("<3 x float>", "-v96:256", 32),
    ("<4 x float>", "", 16),
    ("<2 x half>", "", 4),
    ("[3 x float]", "", 12),
    ("float", "", 4),
    ("i64", "", 8),
)


def loop(ty, extra=""):
    """A loop that starts at element 2 + %i of %x and advances one element per lap."""
    return f'''target datalayout = "{LAYOUT}{extra}"

define spir_kernel void @walk(ptr addrspace(1) %x, ptr addrspace(1) %out, i64 %i, i32 %n) {{
entry:
  %c = getelementptr inbounds {ty}, ptr addrspace(1) %x, i64 2
  %s = getelementptr inbounds {ty}, ptr addrspace(1) %c, i64 %i
  br label %loop

loop:
  %p = phi ptr addrspace(1) [ %s, %entry ], [ %adv, %loop ]
  %k = phi i32 [ 0, %entry ], [ %k.next, %loop ]
  %v = load i8, ptr addrspace(1) %p, align 1
  store i8 %v, ptr addrspace(1) %out, align 1
  %adv = getelementptr inbounds {ty}, ptr addrspace(1) %p, i64 1
  %k.next = add i32 %k, 1
  %again = icmp ult i32 %k.next, %n
  br i1 %again, label %loop, label %done

done:
  ret void
}}
'''


def run_pass(text):
    """The module as the command line leaves it."""
    with tempfile.TemporaryDirectory() as tmp:
        ll = pathlib.Path(tmp) / "k.ll"
        ll.write_text(text)
        subprocess.run([sys.executable, str(PASS), str(ll)], check=True, capture_output=True, text=True)
        return ll.read_text()


class PointerPhiStride(unittest.TestCase):
    def test_every_offset_counts_the_padding(self):
        for ty, extra, stride in CASES:
            with self.subTest(ty=ty, layout=extra):
                out = run_pass(loop(ty, extra))
                self.assertNotIn("phi ptr", out)
                self.assertIn(f"%m2v.p.off = mul i64 %i, {stride}\n", out)
                self.assertIn(f"%m2v.p.off0 = add i64 %m2v.p.off, {2 * stride}\n", out)
                self.assertIn(f"%m2v.p.next = add i64 %m2v.p.idx, {stride}\n", out)

    def test_structs_and_pointers_are_left_alone(self):
        for ty in ("%struct.Row", "[2 x { float, i32 }]", "ptr addrspace(1)"):
            with self.subTest(ty=ty):
                self.assertEqual(run_pass(loop(ty)), loop(ty))

    def test_llvm_allocates_the_same_sizes(self):
        opt = shutil.which(os.environ.get("OPT") or "opt")
        if not opt:
            if os.environ.get("M2V_REQUIRE_E2E"):
                self.fail("opt not found and M2V_REQUIRE_E2E is set (set OPT)")
            self.skipTest("opt not found (set OPT or add it to PATH)")
        for ty, extra, stride in CASES:
            ir = f'''target datalayout = "{LAYOUT}{extra}"

define i64 @step() {{
  %base = inttoptr i64 0 to ptr addrspace(1)
  %next = getelementptr {ty}, ptr addrspace(1) %base, i64 1
  %bytes = ptrtoint ptr addrspace(1) %next to i64
  ret i64 %bytes
}}
'''
            with self.subTest(ty=ty, layout=extra):
                out = subprocess.run([opt, "-passes=instcombine", "-S", "-o", "-", "-"], input=ir, check=True,
                                     capture_output=True, text=True, timeout=30).stdout
                self.assertRegex(out, rf"\bret i64 {stride}\b")


if __name__ == "__main__":
    unittest.main()
