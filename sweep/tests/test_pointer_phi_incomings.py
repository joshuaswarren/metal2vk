"""sweep/pointer_phi_to_index.py counts every incoming of a pointer phi, also one that is not a named value.

A kernel picks a pointer or null (`const device uchar* t = ok ? base + off : nullptr;`), and clang writes the null as a
constant expression: `[ addrspacecast (ptr addrspace(4) null to ptr addrspace(1)), %skip ]`. The pass read only named
incomings, so it took such a phi for one with a single incoming and replaced it by that value, which is defined on
one of the two paths: the module no longer verified (`Instruction does not dominate all uses!`), and clspv refused
it. These tests need no compiler but the last, which asks LLVM's verifier and skips without OPT.
"""
import importlib.util
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pointer_phi_to_index", HERE.parent / "pointer_phi_to_index.py")
pass_ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pass_)

NULL = "addrspacecast (ptr addrspace(4) null to ptr addrspace(1))"
# `p` is a row of `x` or null; the block that reads it runs only for a row, but `join` is reached on both paths
MODULE = """target datalayout = "e-p:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-G1"
target triple = "spir-unknown-unknown"

define spir_kernel void @pick(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %row, i32 %rows) {
entry:
  %live = icmp ult i32 %row, %rows
  br i1 %live, label %take, label %join

take:
  %off = mul i32 %row, 64
  %at = getelementptr inbounds nuw i8, ptr addrspace(1) %x, i32 %off
  br label %join

join:
  %p = phi ptr addrspace(1) [ %at, %take ], [ INCOMING, %entry ]
  br i1 %live, label %read, label %done

read:
  %q = getelementptr inbounds nuw i8, ptr addrspace(1) %p, i32 4
  %v = load i32, ptr addrspace(1) %q, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  br label %done

done:
  ret void
}
"""


def rewrite(text):
    count = [0]
    return pass_.rewrite_function(text, count), count[0]


def function_of(module):
    return module[module.index("define "):]


class Incomings(unittest.TestCase):
    def phi(self, line):
        return pass_.incomings(pass_.PHI.match(line))

    def test_named_values_are_read(self):
        self.assertEqual(self.phi("  %p = phi ptr addrspace(1) [ %at, %take ], [ %x, %entry ]"), [("%at", "%take"), ("%x", "%entry")])
        self.assertEqual(self.phi("  %p = phi ptr [ @table, %a ], [ null, %b ], [ %q.1, %c-d ]"), [("@table", "%a"), ("null", "%b"), ("%q.1", "%c-d")])
        self.assertEqual(self.phi("  %p = phi ptr addrspace(1) [ %at, %take ]"), [("%at", "%take")])

    def test_an_incoming_that_is_not_a_named_value_makes_the_phi_unread(self):
        for other in (NULL, "undef", "poison", "zeroinitializer", "inttoptr (i32 16 to ptr addrspace(1))",
                      "getelementptr inbounds (i8, ptr addrspace(1) @table, i32 4)"):
            with self.subTest(other):
                self.assertIsNone(self.phi(f"  %p = phi ptr addrspace(1) [ %at, %take ], [ {other}, %entry ]"))
                self.assertIsNone(self.phi(f"  %p = phi ptr addrspace(1) [ {other}, %entry ], [ %at, %take ]"))
                self.assertIsNone(self.phi(f"  %p = phi ptr addrspace(1) [ {other}, %entry ]"))


class Rewrite(unittest.TestCase):
    def test_a_phi_of_a_pointer_and_a_null_expression_stays(self):
        text = function_of(MODULE.replace("INCOMING", NULL))
        self.assertEqual(rewrite(text), (text, 0))

    def test_a_phi_with_undef_or_poison_stays(self):
        for other in ("undef", "poison"):
            with self.subTest(other):
                text = function_of(MODULE.replace("INCOMING", other))
                self.assertEqual(rewrite(text), (text, 0))

    def test_a_phi_of_two_pointers_stays(self):
        # two paths, two values, no loop: nothing for the pass to do
        text = function_of(MODULE.replace("INCOMING", "%x"))
        self.assertEqual(rewrite(text), (text, 0))

    def test_a_phi_with_one_incoming_is_still_its_incoming(self):
        # the loop-exit shape the pass drops on purpose: one path, one value
        text = function_of(MODULE).replace("  %p = phi ptr addrspace(1) [ %at, %take ], [ INCOMING, %entry ]\n  br i1 %live, label %read, label %done",
                                           "  br label %read").replace("br i1 %live, label %take, label %join", "br label %take") \
                                  .replace("br label %join", "br label %read") \
                                  .replace("read:\n", "read:\n  %p = phi ptr addrspace(1) [ %at, %take ]\n")
        out, _ = rewrite(text)
        self.assertNotIn("phi ptr", out)
        self.assertIn("%q = getelementptr inbounds nuw i8, ptr addrspace(1) %at, i32 4", out)

    def test_a_loop_phi_with_a_third_path_stays(self):
        # the strided loop the pass rewrites, entered from a second block with a null: two named incomings and one expression
        loop = """define spir_kernel void @walk(ptr addrspace(1) %x, i32 %n, i1 %skip) {
entry:
  br i1 %skip, label %other, label %loop

other:
  br label %loop

loop:
  %p = phi ptr addrspace(1) [ %x, %entry ], [ %next, %loop ]THIRD
  %k = phi i32 [ 0, %entry ], [ %k.next, %loop ]MORE
  %next = getelementptr inbounds i8, ptr addrspace(1) %p, i32 16
  %k.next = add i32 %k, 1
  %again = icmp ult i32 %k.next, %n
  br i1 %again, label %loop, label %done

done:
  ret void
}
"""
        plain = loop.replace("THIRD", "").replace("MORE", "").replace("br i1 %skip, label %other, label %loop", "br label %loop")
        out, count = rewrite(plain)
        self.assertEqual(count, 1)                       # the shape itself is rewritten
        self.assertNotIn("phi ptr", out)
        third = loop.replace("THIRD", f", [ {NULL}, %other ]").replace("MORE", ", [ 0, %other ]")
        self.assertEqual(rewrite(third), (third, 0))

    def test_a_two_hop_constant_stride_sums_the_whole_chain(self):
        # the advance incoming may walk more than one constant GEP before its
        # base reaches the phi; the stride is the summed chain, not the last
        # hop alone (a +=512 loop rewritten with a 256 step reads half memory)
        loop = """define spir_kernel void @strided(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %p = phi ptr addrspace(1) [ %x, %entry ], [ %adv, %loop ]
  %v = load i8, ptr addrspace(1) %p, align 1
  store i8 %v, ptr addrspace(1) %out, align 1
  %a1 = getelementptr inbounds i8, ptr addrspace(1) %p, i32 128
  %adv = getelementptr inbounds i8, ptr addrspace(1) %a1, i32 128
  %i.next = add i32 %i, 1
  %again = icmp ult i32 %i.next, %n
  br i1 %again, label %loop, label %done

done:
  ret void
}
"""
        out, count = rewrite(loop)
        self.assertEqual(count, 1)
        self.assertIn("%m2v.p.next = add i32 %m2v.p.idx, 256\n", out)
        self.assertIn("%m2v.p.idx = phi i32 [ 0, %entry ], [ %m2v.p.next, %loop ]\n", out)

    def test_the_module_still_verifies(self):
        opt = shutil.which(os.environ.get("OPT") or "opt")
        if not opt:
            if os.environ.get("M2V_REQUIRE_E2E"):
                self.fail("opt not found and M2V_REQUIRE_E2E is set (set OPT)")
            self.skipTest("opt not found (set OPT or add it to PATH)")
        with tempfile.TemporaryDirectory() as tmp:
            ll = pathlib.Path(tmp) / "pick.ll"
            ll.write_text(MODULE.replace("INCOMING", NULL))
            before = ll.read_text()
            self.assertEqual(subprocess.run([opt, "-passes=verify", "-disable-output", str(ll)], capture_output=True, text=True, check=False).returncode, 0)
            r = subprocess.run([os.sys.executable, str(HERE.parent / "pointer_phi_to_index.py"), str(ll)], capture_output=True, text=True, check=False)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("rewrote 0 pointer phi(s)", r.stdout)
            self.assertEqual(ll.read_text(), before)
            r = subprocess.run([opt, "-passes=verify", "-disable-output", str(ll)], capture_output=True, text=True, check=False)
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
