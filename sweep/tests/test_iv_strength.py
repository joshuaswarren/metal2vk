"""sweep/iv_strength.py turns iv*factor into an add and folds redundant phis.

The typed-GEP route keeps clang's -O0 loops: a canonical `%i = phi iN [init,%pre],
[%i.next,%latch]` recurrence with `mul iN %i, %stride` in the body — one integer multiply
per iteration for GEMM addressing. The pass must introduce a second induction variable
stepped by stride*step (folded or hoisted to the preheader) and rewrite the mul's uses,
while leaving everything else — a variant factor, a float recurrence, a two-value phi —
byte for byte.
"""
import importlib.util
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("iv_strength", HERE.parent / "iv_strength.py")
pass_ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pass_)

HEAD = """target triple = "spir64-unknown-unknown"

define spir_kernel void @k(ptr addrspace(1) %buf, i32 %n) {
"""

TAIL = """  ret void
}
"""

LOOP = """entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
"""


def process(txt):
    return pass_.process(txt)


class StrengthReduction(unittest.TestCase):
    def test_canonical_self_latch_rewrites_the_exact_recurrence(self):
        latch = (
            "  %i.next = add i32 %i, 1\n"
            "  %more = icmp ult i32 %i.next, %n\n"
        )
        exit_ = "  br i1 %more, label %loop, label %done\ndone:\n" + TAIL
        # Cleanup must not delete instructions already dead before the rewrite.
        independent = "  %already_dead = mul i32 %n, %n\n"
        src = HEAD + LOOP + independent + (
            "  %off = mul i32 %i, 16\n"
            "  store i32 %off, ptr addrspace(1) %buf, align 4\n"
        ) + latch + exit_
        expected = HEAD + LOOP + (
            "  %.ivsr.0 = phi i32 [ 0, %entry ], [ %.ivsr.1, %loop ]\n"
        ) + independent + (
            "  store i32 %.ivsr.0, ptr addrspace(1) %buf, align 4\n"
        ) + latch + "  %.ivsr.1 = add i32 %.ivsr.0, 16\n" + exit_
        self.assertEqual(process(src), (expected, True))

    def test_a_mul_on_the_iv_becomes_a_stepping_phi(self):
        out, changed = process(HEAD + LOOP +
            "  %off = mul i32 %i, %n\n"
            "  %p = getelementptr i32, ptr addrspace(1) %buf, i32 %off\n"
            "  %v = load i32, ptr addrspace(1) %p, align 4\n"
            "  %i.next = add i32 %i, 1\n"
            "  %more = icmp ult i32 %i.next, %n\n"
            "  br i1 %more, label %loop, label %done\n"
            "done:\n"
            "  store i32 %v, ptr addrspace(1) %buf, align 4\n" + TAIL)
        self.assertTrue(changed)
        self.assertNotIn("mul i32 %i", out)              # the per-iteration multiply is gone
        self.assertIn("= phi i32 [ 0, %entry ], [ %.ivsr.", out)   # 0*factor folds to 0
        self.assertIn("= add i32 %.ivsr.", out)          # step' = 1*%n folds to %n
        self.assertNotIn("mul i32", out)                 # nothing hoisted: all folds closed
        self.assertIn("getelementptr i32, ptr addrspace(1) %buf, i32 %.ivsr.", out)

    def test_a_literal_stride_folds_everything_to_constants(self):
        out, changed = process(HEAD + LOOP +
            "  %row = mul i32 %i, 64\n"
            "  %i.next = add i32 %i, 1\n"
            "  br i1 1, label %loop, label %done\n"
            "done:\n"
            "  store i32 %row, ptr addrspace(1) %buf, align 4\n" + TAIL)
        self.assertTrue(changed)
        self.assertNotIn("mul", out)
        self.assertIn("= phi i32 [ 0, %entry ], [ %.ivsr.", out)
        self.assertIn("= add i32 %.ivsr.", out)
        self.assertIn(", 64", out)                       # step' = 1*64 folds to 64

    def test_a_nonconstant_start_and_step_hoist_to_the_preheader(self):
        out, changed = process(HEAD + LOOP +
            "  %off = mul i32 %i, %n\n"
            "  %i.next = add i32 %i, %k\n"
            "  br i1 1, label %loop, label %done\n"
            "done:\n"
            "  store i32 %off, ptr addrspace(1) %buf, align 4\n" + TAIL)
        self.assertTrue(changed)
        self.assertNotIn("mul i32 %i,", out)
        # step*factor = %k*%n and init*factor = 0*%n -> %k*%n must hoist out of the loop
        self.assertIn("= mul i32 %k, %n", out)
        entry, _, rest = out.partition("br label %loop")
        self.assertIn("= mul i32 %k, %n", entry)         # hoisted above the back edge

    def test_a_two_block_loop_gets_its_stepping_in_the_latch(self):
        out, changed = process(HEAD +
            "entry:\n"
            "  br label %hdr\n"
            "hdr:\n"
            "  %i = phi i32 [ 0, %entry ], [ %i.next, %latch ]\n"
            "  %c = icmp ult i32 %i, %n\n"
            "  br i1 %c, label %body, label %exit\n"
            "body:\n"
            "  %off = mul i32 %i, %n\n"
            "  %p = getelementptr i32, ptr addrspace(1) %buf, i32 %off\n"
            "  %v = load i32, ptr addrspace(1) %p, align 4\n"
            "  store i32 %v, ptr addrspace(1) %buf, align 4\n"
            "  br label %latch\n"
            "latch:\n"
            "  %i.next = add i32 %i, 1\n"
            "  br label %hdr\n"
            "exit:\n" + TAIL)
        self.assertTrue(changed)
        self.assertNotIn("mul i32 %i", out)
        latch = out.partition("latch:")[2]
        self.assertIn("= add i32 %.ivsr.", latch.split("br label")[0])  # stepping in latch

    def test_a_sub_recurrence_steps_the_derived_phi_down(self):
        out, changed = process(HEAD + LOOP +
            "  %off = mul i32 %i, 64\n"
            "  %i.next = sub i32 %i, 1\n"
            "  br i1 1, label %loop, label %done\n"
            "done:\n"
            "  store i32 %off, ptr addrspace(1) %buf, align 4\n" + TAIL)
        self.assertTrue(changed)
        self.assertNotIn("mul", out)
        self.assertIn("= sub i32 %.ivsr.", out)

    def test_every_use_of_the_mul_moves_to_the_stepping_phi(self):
        out, changed = process(HEAD + LOOP +
            "  %off = mul i32 %i, 64\n"
            "  %p = getelementptr i32, ptr addrspace(1) %buf, i32 %off\n"
            "  %q = getelementptr i32, ptr addrspace(1) %buf, i32 %off\n"
            "  %i.next = add i32 %i, 1\n"
            "  br i1 1, label %loop, label %done\n"
            "done:\n" + TAIL)
        self.assertTrue(changed)
        self.assertNotIn("%off", out)
        self.assertEqual(out.count("getelementptr i32, ptr addrspace(1) %buf, i32 %.ivsr."), 2)


class WhatStays(unittest.TestCase):
    def test_quoted_mul_definition_and_use_survive_an_unquoted_rewrite(self):
        quoted_def = '  %"row offset" = mul i32 %i, 16\n'
        quoted_use = '  store i32 %"row offset", ptr addrspace(1) %buf, align 4\n'
        src = HEAD + LOOP + quoted_def + quoted_use + (
            "  %off = mul i32 %i, 16\n"
            "  store i32 %off, ptr addrspace(1) %buf, align 4\n"
            "  %i.next = add i32 %i, 1\n"
            "  %more = icmp ult i32 %i.next, %n\n"
            "  br i1 %more, label %loop, label %done\n"
            "done:\n"
        ) + TAIL
        out, changed = process(src)
        self.assertTrue(changed)
        self.assertIn(quoted_def + quoted_use, out)
        self.assertNotIn("%off", out)
        self.assertIn("store i32 %.ivsr.0, ptr addrspace(1) %buf, align 4", out)

    def test_a_variant_factor_is_not_strength_reduced(self):
        src = HEAD + LOOP + (
            "  %j = add i32 %i, %n\n"
            "  %off = mul i32 %i, %j\n"
            "  %i.next = add i32 %i, 1\n"
            "  br i1 1, label %loop, label %done\n"
            "done:\n"
            "  store i32 %off, ptr addrspace(1) %buf, align 4\n") + TAIL
        out, changed = process(src)
        self.assertFalse(changed)   # %j re-evaluates each iteration: mul stays

    def test_a_float_recurrence_is_not_value_exact(self):
        src = HEAD + LOOP + (
            "  %x = fmul float %i.f, 2.000000e+00\n"
            "  %i.next = add i32 %i, 1\n"
            "  %i.f = phi float [ 0.000000e+00, %entry ], [ %f.next, %loop ]\n"
            "  %f.next = fadd float %i.f, 1.000000e+00\n"
            "  br i1 1, label %loop, label %done\n"
            "done:\n"
            "  store float %x, ptr addrspace(1) %buf, align 4\n") + TAIL
        out, changed = process(src)
        self.assertFalse(changed)

    def test_a_mul_not_on_the_iv_stays(self):
        src = HEAD + LOOP + (
            "  %off = mul i32 %n, %n\n"
            "  %i.next = add i32 %i, 1\n"
            "  br i1 1, label %loop, label %done\n"
            "done:\n"
            "  store i32 %off, ptr addrspace(1) %buf, align 4\n") + TAIL
        out, changed = process(src)
        self.assertFalse(changed)

    def test_a_phi_that_is_not_a_recurrence_keeps_its_muls(self):
        src = HEAD + (
            "entry:\n"
            "  br i1 1, label %a, label %b\n"
            "a:\n"
            "  br label %join\n"
            "b:\n"
            "  br label %join\n"
            "join:\n"
            "  %i = phi i32 [ 1, %a ], [ 2, %b ]\n"
            "  %off = mul i32 %i, %n\n"
            "  store i32 %off, ptr addrspace(1) %buf, align 4\n") + TAIL
        out, changed = process(src)
        self.assertFalse(changed)

    def test_a_loop_without_a_dominating_header_is_left_alone(self):
        # %next arrives from %other, which is not dominated by %hdr (entry skips it).
        src = HEAD + (
            "entry:\n"
            "  br i1 1, label %hdr, label %other\n"
            "hdr:\n"
            "  %i = phi i32 [ 0, %entry ], [ %i.next, %other ]\n"
            "  %off = mul i32 %i, %n\n"
            "  br label %other\n"
            "other:\n"
            "  %i.next = add i32 %i, 1\n"
            "  store i32 %off, ptr addrspace(1) %buf, align 4\n"
            "  br i1 1, label %hdr, label %done\n"
            "done:\n") + TAIL
        out, changed = process(src)
        self.assertFalse(changed)


class RedundantPhis(unittest.TestCase):
    def test_identical_incomings_collapse(self):
        src = HEAD + (
            "entry:\n"
            "  br i1 1, label %a, label %b\n"
            "a:\n"
            "  br label %join\n"
            "b:\n"
            "  br label %join\n"
            "join:\n"
            "  %p = phi i32 [ %n, %a ], [ %n, %b ]\n"
            "  store i32 %p, ptr addrspace(1) %buf, align 4\n") + TAIL
        out, changed = process(src)
        self.assertTrue(changed)
        self.assertNotIn("phi", out)
        self.assertIn("store i32 %n", out)

    def test_self_incoming_collapses_to_the_other_value(self):
        src = HEAD + (
            "entry:\n"
            "  br i1 1, label %a, label %b\n"
            "a:\n"
            "  br label %join\n"
            "b:\n"
            "  br label %join\n"
            "join:\n"
            "  %p = phi i32 [ %n, %a ], [ %p, %b ]\n"
            "  store i32 %p, ptr addrspace(1) %buf, align 4\n") + TAIL
        out, changed = process(src)
        self.assertTrue(changed)
        self.assertIn("store i32 %n", out)

    def test_identical_phis_in_one_block_merge(self):
        src = HEAD + (
            "entry:\n"
            "  br i1 1, label %a, label %b\n"
            "a:\n"
            "  br label %join\n"
            "b:\n"
            "  br label %join\n"
            "join:\n"
            "  %p = phi i32 [ %x, %a ], [ %y, %b ]\n"
            "  %q = phi i32 [ %x, %a ], [ %y, %b ]\n"
            "  store i32 %p, ptr addrspace(1) %buf, align 4\n"
            "  store i32 %q, ptr addrspace(1) %buf, align 4\n") + TAIL
        # %x/%y are args here — declare them
        src = src.replace("@k(ptr addrspace(1) %buf, i32 %n)",
                          "@k(ptr addrspace(1) %buf, i32 %n, i32 %x, i32 %y)")
        out, changed = process(src)
        self.assertTrue(changed)
        self.assertEqual(out.count("phi i32"), 1)
        self.assertEqual(out.count("store i32 %p"), 2)   # %q's uses rewrote to %p

    def test_identical_phi_incomings_with_different_types_do_not_merge(self):
        src = HEAD + (
            "entry:\n"
            "  %take_a = icmp ne i32 %n, 0\n"
            "  br i1 %take_a, label %a, label %b\n"
            "a:\n"
            "  br label %join\n"
            "b:\n"
            "  br label %join\n"
            "join:\n"
            "  %narrow = phi i32 [ 1, %a ], [ 2, %b ]\n"
            "  %wide = phi i64 [ 1, %a ], [ 2, %b ]\n"
            "  store i32 %narrow, ptr addrspace(1) %buf, align 4\n"
            "  store i64 %wide, ptr addrspace(1) %buf, align 8\n") + TAIL
        out, changed = process(src)
        self.assertFalse(changed)
        self.assertEqual(out, src)

    def test_a_single_incoming_exit_phi_collapses(self):
        src = HEAD + LOOP + (
            "  %i.next = add i32 %i, 1\n"
            "  br i1 1, label %loop, label %done\n"
            "done:\n"
            "  %r = phi i32 [ %i, %loop ]\n"
            "  store i32 %r, ptr addrspace(1) %buf, align 4\n") + TAIL
        out, changed = process(src)
        self.assertTrue(changed)
        self.assertIn("store i32 %i,", out)

    def test_a_two_value_phi_stays(self):
        src = HEAD + (
            "entry:\n"
            "  br i1 1, label %a, label %b\n"
            "a:\n"
            "  br label %join\n"
            "b:\n"
            "  br label %join\n"
            "join:\n"
            "  %p = phi i32 [ %x, %a ], [ %y, %b ]\n"
            "  store i32 %p, ptr addrspace(1) %buf, align 4\n") + TAIL
        src = src.replace("@k(ptr addrspace(1) %buf, i32 %n)",
                          "@k(ptr addrspace(1) %buf, i32 %n, i32 %x, i32 %y)")
        out, changed = process(src)
        self.assertFalse(changed)

    def test_a_module_without_the_shapes_is_a_no_op(self):
        src = HEAD + (
            "entry:\n"
            "  %v = load i32, ptr addrspace(1) %buf, align 4\n"
            "  store i32 %v, ptr addrspace(1) %buf, align 4\n") + TAIL
        out, changed = process(src)
        self.assertFalse(changed)
        self.assertEqual(out, src)


if __name__ == "__main__":
    unittest.main()
