#!/usr/bin/env python3
"""mul_overflow_check.py and threadgroup_vectors_to_scalars.py: two IR shapes clspv cannot finish.

  Text       the passes on LLVM IR text, with no compiler. Every address the second one rewrites is computed before and after,
             for random indices, and has to be the same byte. A module without the shape comes back as it went in.
  Verifier   LLVM checks the output, and runs its -O3 pipeline on it: the intrinsic clspv has no lowering for is there without
             the pass and gone with it. Needs OPT.
  FrontDoor  tools/m2v-compile on cases/clspv_shapes.metal gives spirv-val clean modules. Needs CLANG, OPT and CLSPV.

A missing tool skips its layer, or fails it when M2V_REQUIRE_E2E is set.
"""
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CASE = ROOT / "cases" / "clspv_shapes.metal"
sys.path.insert(0, str(HERE.parent))
import mul_overflow_check as overflow
import threadgroup_vectors_to_scalars as vectors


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


VECTORS = """%"struct.metal::bfloat4" = type { i16, i16, i16, i16 }
%"struct.metal::bfloat3" = type { i16, i16, i16, i16 }
%struct.Mine = type { i16, i16 }

@k.tg = internal addrspace(3) global [64 x %"struct.metal::bfloat4"] undef, align 2
@k.three = internal addrspace(3) global [6 x %"struct.metal::bfloat3"] undef, align 2
@k.mine = internal addrspace(3) global [8 x %struct.Mine] undef, align 2

define spir_kernel void @k(i32 %a, i32 %b, ptr addrspace(1) %o) {
  %1 = getelementptr inbounds nuw %"struct.metal::bfloat4", ptr addrspace(3) @k.tg, i32 %a
  %2 = getelementptr inbounds nuw i16, ptr addrspace(3) %1, i32 %b
  store i16 1, ptr addrspace(3) %2, align 2
  %3 = getelementptr inbounds nuw [64 x %"struct.metal::bfloat4"], ptr addrspace(3) @k.tg, i32 0, i32 %b
  %4 = getelementptr inbounds nuw %"struct.metal::bfloat4", ptr addrspace(3) %3, i32 0, i32 2
  store i16 2, ptr addrspace(3) %4, align 2
  %q = getelementptr inbounds [64 x %"struct.metal::bfloat4"], ptr addrspace(3) @k.tg, i32 0, i32 %b, i32 3
  store i16 3, ptr addrspace(3) %q, align 2
  %5 = getelementptr inbounds nuw i16, ptr addrspace(3) getelementptr inbounds nuw (%"struct.metal::bfloat4", ptr addrspace(3) @k.tg, i32 5), i32 %a
  store i16 4, ptr addrspace(3) %5, align 2
  %6 = getelementptr %"struct.metal::bfloat3", ptr addrspace(3) @k.three, i32 %b
  store i16 5, ptr addrspace(3) %6, align 2
  %7 = getelementptr %struct.Mine, ptr addrspace(3) @k.mine, i32 %b, i32 1
  store i16 6, ptr addrspace(3) %7, align 2
  %8 = getelementptr %"struct.metal::bfloat4", ptr addrspace(1) %o, i32 %a
  store i16 7, ptr addrspace(1) %8, align 2
  ret void
}
"""
SIZE = {"i8": 1, "i16": 2, '%"struct.metal::bfloat4"': 8, '%"struct.metal::bfloat3"': 8, "%struct.Mine": 4}


def addresses(text, a, b):
    """The (object, byte) of every store in the text, computed instruction by instruction. All fields are 16 bits wide."""
    values, out = {"%a": a, "%b": b, "%o": ("%o", 0)}, []

    def number(tok):
        return values[tok] if tok.startswith("%") else int(tok)

    def step(ty, base, idx):
        obj, at = base
        array = re.fullmatch(r"\[\d+ x (.*)\]", ty)
        if array:
            assert idx[0] == 0
            ty, idx = array[1], idx[1:]
        return obj, at + idx[0] * SIZE[ty] + (2 * idx[1] if len(idx) > 1 else 0)

    def pointer(tok):
        m = re.fullmatch(r"getelementptr [\w ]*\((.*), ptr addrspace\(3\) (@[\w.]+), i32 (\d+)\)", tok)
        if m:
            return step(m[1], (m[2], 0), [int(m[3])])
        return (tok, 0) if tok.startswith("@") else values[tok]

    for ln in text.splitlines():
        if m := re.match(r"\s*(%\S+) = (mul|add) i32 (\S+), (\S+)$", ln):
            x, y = number(m[3]), number(m[4])
            values[m[1]] = x * y if m[2] == "mul" else x + y
        elif m := re.match(r"\s*(%\S+) = getelementptr (?:inbounds )?(?:nuw )?(\[.*?\]|%\"[^\"]*\"|\S+), ptr addrspace\(\d\) (.*?((?:, i32 [%\w.]+)+))$", ln):
            base = m[3][: -len(m[4])]
            values[m[1]] = step(m[2], pointer(base), [number(i) for i in re.findall(r"i32 ([%\w.]+)", m[4])])
        elif m := re.match(r"\s*store i16 (\d+), ptr addrspace\(\d\) (\S+), align 2$", ln):
            out.append((int(m[1]), values[m[2]]))
    return out


class VectorsText(unittest.TestCase):
    def test_every_store_goes_to_the_same_byte(self):
        out, n = vectors.rewrite(VECTORS)
        self.assertEqual(n, 2)
        rng = random.Random(2)
        for _ in range(200):
            a, b = rng.randrange(48), rng.randrange(6)
            want = addresses(VECTORS, a, b)
            self.assertEqual(len(want), 7)
            self.assertEqual(addresses(out, a, b), want)

    MIXED_GEP = '''%"struct.metal::bfloat4" = type { i16, i16, i16, i16 }
@tg = internal addrspace(3) global [4 x %"struct.metal::bfloat4"] zeroinitializer

define void @k(i64 %index) {
entry:
  %p = getelementptr [4 x %"struct.metal::bfloat4"], ptr addrspace(3) @tg, i64 0, i64 %index, i32 2
  %v = load i16, ptr addrspace(3) %p, align 2
  ret void
}
'''

    def test_mixed_width_gep_keeps_the_element_indexs_type(self):
        """w12 on f8da897d: an array GEP with an i64 element index and an i32 struct-field
        selector came out as mul i32 %index, 4 — ill-typed IR. The mul, the field add and the
        scalar GEP's index carry the element index's own type."""
        out, n = vectors.rewrite(self.MIXED_GEP)
        self.assertEqual(n, 1)
        self.assertIn("%p.scalar = mul i64 %index, 4", out)
        self.assertIn("%p.scalar.field = add i64 %p.scalar, 2", out)
        self.assertIn("%p = getelementptr i16, ptr addrspace(3) @tg, i64 %p.scalar.field", out)
        self.assertNotIn("mul i32 %index", out)
        self.assertNotIn("add i32 %p.scalar", out)
    def test_only_the_shims_vectors_in_threadgroup_memory_change(self):
        out, _ = vectors.rewrite(VECTORS)
        self.assertIn("@k.tg = internal addrspace(3) global [256 x i16] undef, align 2", out)
        self.assertIn("@k.three = internal addrspace(3) global [24 x i16] undef, align 2", out)
        self.assertIn("@k.mine = internal addrspace(3) global [8 x %struct.Mine] undef, align 2", out)
        self.assertIn('%8 = getelementptr %"struct.metal::bfloat4", ptr addrspace(1) %o, i32 %a', out)
        self.assertNotRegex(out, r'getelementptr[^\n]*metal::bfloat[^\n]*addrspace\(3\)')

    def test_a_use_the_pass_does_not_read_leaves_the_module(self):
        whole = VECTORS.replace("  store i16 1, ptr addrspace(3) %2, align 2\n", '  %w = load %"struct.metal::bfloat4", ptr addrspace(3) %1, align 2\n')
        self.assertNotEqual(whole, VECTORS)
        out, n = vectors.rewrite(whole)
        self.assertEqual(n, 1)  # the bfloat3 array still changes
        self.assertIn('@k.tg = internal addrspace(3) global [64 x %"struct.metal::bfloat4"] undef, align 2', out)
        self.assertIn('%1 = getelementptr inbounds nuw %"struct.metal::bfloat4", ptr addrspace(3) @k.tg, i32 %a', out)

    def test_a_module_with_the_names_the_pass_gives_stays(self):
        text = VECTORS.replace("%q", "%gep1.scalar")
        self.assertNotEqual(text, VECTORS)
        self.assertEqual(vectors.rewrite(text), (text, 0))

    def test_a_module_without_such_an_array_stays(self):
        text = VECTORS.replace("addrspace(3)", "addrspace(1)")
        self.assertEqual(vectors.rewrite(text), (text, 0))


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

    def test_the_flat_arrays_verify(self):
        self.opt("verify", VECTORS)
        self.opt("verify", vectors.rewrite(VECTORS)[0])


class FrontDoor(unittest.TestCase):
    def test_both_kernels_are_valid_spirv(self):
        clang, opt, clspv, val = (tool(*t) for t in (("CLANG", "clang"), ("OPT", "opt"), ("CLSPV", "clspv"), ("SPIRV_VAL", "spirv-val")))
        dis = tool("SPIRV_DIS", "spirv-dis")
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, CLANG=clang, OPT=opt, CLSPV=clspv, PATH=os.pathsep.join([str(pathlib.Path(val).parent), os.environ["PATH"]]))
            text = {}
            for name in ("overflow_check", "threadgroup_bfloat4"):
                r = subprocess.run([sys.executable, str(ROOT / "tools/m2v-compile"), "--msl", str(CASE), "--name", name, "--out", td,
                                    "--cache", str(pathlib.Path(td) / "cache")], env=env, capture_output=True, text=True, timeout=600,
                                   check=False)
                spv = pathlib.Path(td) / f"{name}.spv"
                self.assertTrue(spv.exists(), r.stdout + r.stderr)
                v = subprocess.run([val, "--target-env", "vulkan1.3", str(spv)], capture_output=True, text=True, check=False)
                self.assertEqual(v.returncode, 0, v.stdout + v.stderr)
                text[name] = subprocess.run([dis, "--no-color", str(spv)], capture_output=True, text=True, check=True).stdout
        self.assertIn("OpUMulExtended", text["overflow_check"])


if __name__ == "__main__":
    unittest.main()
