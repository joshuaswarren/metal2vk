"""Threadgroup scalarization must consume every GEP operand or decline."""

import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import threadgroup_vectors_to_scalars as vectors

BFLOAT4 = '%"struct.metal::bfloat4"'


def module(arg, indices, suffix=""):
    return f'''target datalayout = "e-p:32:32-i64:64"
{BFLOAT4} = type {{ i16, i16, i16, i16 }}
@tg = internal addrspace(3) global [8 x {BFLOAT4}] undef, align 2

define i16 @read({arg}) {{
entry:
  %p = getelementptr [8 x {BFLOAT4}], ptr addrspace(3) @tg, {indices}{suffix}
  %value = load i16, ptr addrspace(3) %p, align 2
  ret i16 %value
}}
'''


class ThreadgroupGepOperands(unittest.TestCase):
    def test_narrow_index_leaves_the_whole_candidate_unchanged(self):
        for width in (8, 16):
            with self.subTest(width=width):
                original = module(f"i{width} %lane", f"i32 0, i{width} %lane")
                self.assertEqual(vectors.rewrite(original), (original, 0))

    def test_poison_index_is_not_mistaken_for_metadata(self):
        original = module("", "i32 0, i32 poison")
        self.assertEqual(vectors.rewrite(original), (original, 0))

    def test_continued_index_is_not_mistaken_for_the_end_of_the_gep(self):
        original = module("i16 %lane", "i32 0 ; array base\n    , i16 %lane")
        self.assertEqual(vectors.rewrite(original), (original, 0))

    def test_complete_supported_gep_preserves_its_suffix(self):
        original = module("i64 %lane", "i32 0, i64 %lane, i32 2", ", !m2v.test !0 ; comment") + "\n!0 = !{}\n"
        actual, count = vectors.rewrite(original)
        self.assertEqual(count, 1)
        self.assertIn("@tg = internal addrspace(3) global [32 x i16]", actual)
        self.assertIn("%p.scalar = mul i64 %lane, 4", actual)
        self.assertIn("%p.scalar.field = add i64 %p.scalar, 2", actual)
        self.assertIn("getelementptr i16, ptr addrspace(3) @tg, i64 %p.scalar.field, !m2v.test !0 ; comment", actual)

    def test_assembler_accepts_original_and_result(self):
        llvm_as = shutil.which("llvm-as")
        if llvm_as is None:
            self.skipTest("llvm-as not installed")
        version = subprocess.check_output([llvm_as, "--version"], text=True, timeout=10)
        match = re.search(r"LLVM version (\d+)", version)
        flags = ["-opaque-pointers"] if match and int(match[1]) < 15 else []
        samples = (
            module("i16 %lane", "i32 0, i16 %lane"),
            module("i16 %lane", "i32 0 ; array base\n    , i16 %lane"),
            module("i64 %lane", "i32 0, i64 %lane, i32 2", ", !m2v.test !0") + "\n!0 = !{}\n",
        )
        for original in samples:
            with self.subTest(module=original):
                for text in (original, vectors.rewrite(original)[0]):
                    result = subprocess.run([llvm_as, *flags, "-o", "/dev/null", "-"], input=text,
                                            text=True, capture_output=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stderr)
