#!/usr/bin/env python3
"""mul_overflow_check.py: the IR shape clspv cannot finish.

  Text       the pass on LLVM IR text, with no compiler. A module without the shape comes back as it went in.
  Verifier   LLVM checks the output, and runs its -O3 pipeline on it: the intrinsic clspv has no lowering for is there without
             the pass and gone with it. Needs OPT.

A missing tool skips its layer, or fails it when M2V_REQUIRE_E2E is set.
"""
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
import mul_overflow_check as overflow


def tool(env, name):
    path = shutil.which(os.environ.get(env) or name)
    if path:
        return path
    if os.environ.get("M2V_REQUIRE_E2E"):
        raise AssertionError(f"{env} / {name} not found")
    raise unittest.SkipTest(f"{env} / {name} not found")


CHECK = """target triple = "spir"

define spir_kernel void @k(i32 %a, i32 %b, i16 %h, ptr addrspace(1) %o) {
  %1 = zext i32 %a to i64
  %2 = zext i32 %b to i64
  %3 = mul nuw i64 %1, %2
  %4 = icmp ugt i64 %3, 4294967295
  %5 = select i1 %4, i32 7, i32 9
  store i32 %5, ptr addrspace(1) %o, align 4
  %6 = zext i16 %h to i64
  %7 = mul i64 %6, 4000000000
  %8 = icmp ult i64 %7, 4294967296, !note !0
  %9 = zext i1 %8 to i32
  %10 = getelementptr i32, ptr addrspace(1) %o, i32 1
  store i32 %9, ptr addrspace(1) %10, align 4
  ret void
}

!0 = !{}
"""


class OverflowText(unittest.TestCase):
    def test_the_check_reads_the_upper_half(self):
        out, n = overflow.rewrite(CHECK)
        self.assertEqual(n, 2)
        self.assertIn("  %mulhi.0 = call spir_func i32 @_Z6mul_hijj(i32 %a, i32 %b)\n  %4 = icmp ne i32 %mulhi.0, 0\n", out)
        # a narrower factor widens to 32 bits, a constant above 2^31 is printed signed, and what follows the compare stays
        self.assertIn("  %mulhi.1.0 = zext i16 %h to i32\n  %mulhi.1 = call spir_func i32 @_Z6mul_hijj(i32 %mulhi.1.0, i32 -294967296)\n"
                      "  %8 = icmp eq i32 %mulhi.1, 0, !note !0\n", out)
        self.assertEqual(out.count("declare spir_func i32 @_Z6mul_hijj(i32, i32)"), 1)
        self.assertIn("  %3 = mul nuw i64 %1, %2\n", out)

    def test_the_upper_half_decides_each_compare(self):
        # what the four rewrites stand on, at the edges and at random
        rng = random.Random(1)
        edge = [0, 1, 2, 65535, 65536, 65537, 2**31, 2**32 - 1]
        pairs = [(a, b) for a in edge for b in edge] + [(rng.getrandbits(32), rng.getrandbits(rng.randrange(1, 33))) for _ in range(2000)]
        compare = {"ugt": int.__gt__, "uge": int.__ge__, "ult": int.__lt__, "ule": int.__le__}
        seen = set()
        for (pred, limit), hi in overflow.CHECKS.items():
            for a, b in pairs:
                want = compare[pred](a * b, limit)
                self.assertEqual(want, (a * b >> 32 != 0) if hi == "ne" else (a * b >> 32 == 0), (pred, limit, a, b))
                seen.add((pred, want))
        self.assertEqual(len(seen), 8)

    def test_other_compares_stay(self):
        for old, new in (("icmp ugt i64 %3, 4294967295", "icmp ugt i64 %3, 4294967294"), ("icmp ugt i64 %3, 4294967295", "icmp sgt i64 %3, 4294967295"),
                         ("icmp ugt i64 %3, 4294967295", "icmp uge i64 %3, 4294967295"), ("zext i32 %b to i64", "sext i32 %b to i64"),
                         ("icmp ugt i64 %3, 4294967295", "icmp ugt i64 %1, 4294967295")):
            with self.subTest(new):
                text = CHECK.replace(old, new).replace("icmp ult i64 %7, 4294967296", "icmp ult i64 %7, 5")
                self.assertNotEqual(text, CHECK)
                self.assertEqual(overflow.rewrite(text), (text, 0))

    def test_a_name_the_module_has_is_not_given_again(self):
        text = CHECK.replace("%9", "%mulhi.0")
        out, n = overflow.rewrite(text)
        self.assertEqual(n, 2)
        names = re.findall(r"^  (%\S+) = ", out, re.M)
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("  %4 = icmp ne i32 %mulhi_.0, 0\n", out)

    def test_values_of_another_function_are_not_read(self):
        text = CHECK + "\ndefine void @g(i64 %x, ptr addrspace(1) %o) {\n  %4 = icmp ugt i64 %3, 4294967295\n  ret void\n}\n"
        out, n = overflow.rewrite(text)
        self.assertEqual(n, 2)
        self.assertIn("  %4 = icmp ugt i64 %3, 4294967295\n  ret void", out)


class Verifier(unittest.TestCase):
    def opt(self, passes, text):
        r = subprocess.run([tool("OPT", "opt"), f"-passes={passes}", "-S", "-", "-o", "-"], input=text, capture_output=True, text=True, timeout=120,
                           check=False)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return r.stdout

    def test_llvm_folds_the_check_only_without_the_pass(self):
        self.assertIn("@llvm.umul.with.overflow.i32(", self.opt("default<O3>", CHECK))
        out = self.opt("default<O3>", overflow.rewrite(CHECK)[0])
        self.assertNotIn("with.overflow", out)
        self.assertEqual(len(re.findall(r"call [^\n]*@_Z6mul_hijj\(", out)), 2)

if __name__ == "__main__":
    unittest.main()
