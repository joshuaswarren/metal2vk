"""sweep/dead_alloca.py removes only what cannot be observed.

The typed-GEP route leaves clang's -O0 temporaries in the module: a private slot that is only
ever written (or just scoped by lifetime markers) is a dead OpVariable for clspv, and the
generic addrspacecast pair around a `this` pointer is two instructions the backend emits for
no value. The pass must remove exactly those — a slot anything reads, escapes, or hits with
a volatile/atomic access stays, byte for byte, and so does a round trip through a non-generic
space (a non-generic addrspacecast may translate bits, so it is not a foldable identity).
"""
import importlib.util
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dead_alloca", HERE.parent / "dead_alloca.py")
pass_ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pass_)

HEAD = """target triple = "spir64-unknown-unknown"

define spir_kernel void @k(ptr addrspace(1) %buf) {
"""

TAIL = """  ret void
}
"""


def module(body, head=HEAD, tail=TAIL):
    return head + body + tail


def process(txt):
    return pass_.process(txt)


class DeadSlots(unittest.TestCase):
    def test_a_slot_that_is_only_written_and_scoped_is_removed_wholesale(self):
        out, changed = process(module(
            "  %a = alloca [4 x float], align 16\n"
            "  call void @llvm.lifetime.start.p0(i64 16, ptr %a)\n"
            "  %g = getelementptr inbounds [4 x float], ptr %a, i64 0, i64 2\n"
            "  %v = fadd float 1.000000e+00, 2.000000e+00\n"
            "  store float %v, ptr %g, align 4\n"
            "  call void @llvm.lifetime.end.p0(i64 16, ptr %a)\n"))
        self.assertTrue(changed)
        self.assertNotIn("alloca", out)
        self.assertNotIn("llvm.lifetime", out)
        self.assertNotIn("getelementptr", out)
        self.assertNotIn("store", out)
        # the dead store's operand chain dies with it — the fadd has no live user
        self.assertNotIn("fadd", out)

    def test_a_store_only_slot_still_costs_nothing(self):
        # memset destination writes are dead when nothing reads the slot.
        out, changed = process(module(
            "  %a = alloca i8, align 1\n"
            "  call void @llvm.memset.p0.i64(ptr %a, i8 0, i64 64, i1 false)\n"))
        self.assertTrue(changed)
        self.assertNotIn("alloca", out)
        self.assertNotIn("memset", out)

    def test_a_memcpy_destination_is_removed_but_a_source_is_read(self):
        out, _ = process(module(
            "  %dst = alloca [8 x i8], align 4\n"
            "  call void @llvm.memcpy.p0.p1.i64(ptr %dst, ptr addrspace(1) %buf, i64 8, i1 false)\n"))
        self.assertNotIn("%dst", out)
        self.assertNotIn("memcpy", out)
        out, changed = process(module(
            "  %src = alloca [8 x i8], align 4\n"
            "  call void @llvm.memcpy.p1.p0.i64(ptr addrspace(1) %buf, ptr %src, i64 8, i1 false)\n"))
        self.assertFalse(changed)   # the slot is read: removing it would change the copy

    def test_a_volatile_write_keeps_the_slot(self):
        src = module(
            "  %a = alloca i32, align 4\n"
            "  call void @llvm.memset.p0.i64(ptr %a, i8 0, i64 4, i1 true)\n")
        out, changed = process(src)
        self.assertFalse(changed)


class LiveSlots(unittest.TestCase):
    def test_a_loaded_slot_and_everything_feeding_it_survives(self):
        src = module(
            "  %a = alloca float, align 4\n"
            "  store float 1.000000e+00, ptr %a, align 4\n"
            "  %v = load float, ptr %a, align 4\n"
            "  store float %v, ptr addrspace(1) %buf, align 4\n")
        out, changed = process(src)
        self.assertFalse(changed)

    def test_an_escaped_pointer_keeps_the_slot(self):
        # the slot is stored as a value: some other access may read it.
        src = module(
            "  %a = alloca i32, align 4\n"
            "  store ptr %a, ptr addrspace(1) %buf, align 8\n")
        out, changed = process(src)
        self.assertFalse(changed)

    def test_storing_an_adapter_result_keeps_its_stack_slot(self):
        src = module(
            "  %slot = alloca [4 x i32], align 16\n"
            "  %element = getelementptr [4 x i32], ptr %slot, i64 0, i64 1\n"
            "  %generic = addrspacecast ptr %element to ptr addrspace(4)\n"
            "  store ptr addrspace(4) %generic, ptr addrspace(1) %buf, align 8\n")
        self.assertEqual(process(src), (src, False))

    def test_store_checks_adapter_value_even_when_slot_is_destination(self):
        src = module(
            "  %slot = alloca ptr, align 8\n"
            "  %alias = freeze ptr %slot\n"
            "  store ptr %alias, ptr %slot, align 8\n")
        self.assertEqual(process(src), (src, False))

    def test_memmove_checks_adapter_source_even_when_slot_is_destination(self):
        src = module(
            "  %slot = alloca [8 x i8], align 8\n"
            "  %src = getelementptr [8 x i8], ptr %slot, i64 0, i64 4\n"
            "  call void @llvm.memmove.p0.p0.i64(ptr %slot, ptr %src, i64 4, i1 false)\n")
        self.assertEqual(process(src), (src, False))

    def test_an_opaque_call_keeps_the_slot(self):
        src = module(
            "  %a = alloca i32, align 4\n"
            "  call void @device_fn(ptr %a)\n")
        out, changed = process(src)
        self.assertFalse(changed)

    def test_a_compared_pointer_keeps_the_slot(self):
        src = module(
            "  %a = alloca i32, align 4\n"
            "  %c = icmp eq ptr %a, null\n"
            "  br i1 %c, label %t, label %f\n"
            "t:\n"
            "  store float 0.000000e+00, ptr addrspace(1) %buf\n"
            "f:\n")
        out, changed = process(src)
        self.assertFalse(changed)

    def test_a_dead_cone_reaching_generic_space_stays(self):
        # uzu Gemm_v1: write-only sroa slices whose copies pass through a generic view
        # (addrspacecast to addrspace(4), or a memcpy's generic half) look dead, but
        # removing them let the -O2 step re-granulate the surviving byte accesses and
        # produced a GEP(GEP) pair clspv's pointer pass cannot re-base — the sweep then
        # drops the module on the gepfromgep-skip marker. Dead generic-space text stays.
        out, changed = process(module(
            "  %src = alloca [3 x i8], align 1\n"
            "  %dst = alloca [3 x i8], align 1\n"
            "  %gsrc = addrspacecast ptr %src to ptr addrspace(4)\n"
            "  call void @llvm.memcpy.p0.p4.i32(ptr %dst, ptr addrspace(4) %gsrc, i32 3, i1 false)\n"))
        self.assertIn("%dst = alloca", out)   # old pass removed %dst + the copy wholesale
        self.assertIn("memcpy", out)

    def test_a_write_only_slot_without_generic_material_still_dies(self):
        out, changed = process(module(
            "  %a = alloca [3 x i8], align 1\n"
            "  call void @llvm.memset.p0.i32(ptr %a, i8 0, i32 3, i1 false)\n"))
        self.assertTrue(changed)
        self.assertNotIn("alloca", out)

    def test_a_lifetime_marker_on_a_live_slot_stays(self):
        out, changed = process(module(
            "  %a = alloca float, align 4\n"
            "  call void @llvm.lifetime.start.p0(i64 4, ptr %a)\n"
            "  %v = load float, ptr %a, align 4\n"
            "  store float %v, ptr addrspace(1) %buf, align 4\n"
            "  call void @llvm.lifetime.end.p0(i64 4, ptr %a)\n"))
        self.assertFalse(changed)
        self.assertIn("llvm.lifetime", out)


class CastFolds(unittest.TestCase):
    def test_a_generic_round_trip_folds_to_the_original_pointer(self):
        out, changed = process(module(
            "  %a = alloca i32, align 4\n"
            "  %r = addrspacecast ptr %a to ptr addrspace(4)\n"
            "  %q = addrspacecast ptr addrspace(4) %r to ptr\n"
            "  store i32 1, ptr %q, align 4\n"
            "  %v = load i32, ptr %a, align 4\n"
            "  store i32 %v, ptr addrspace(1) %buf, align 4\n"))
        self.assertTrue(changed)
        self.assertNotIn("addrspacecast", out)   # both halves: %q folded, %r left dead
        self.assertIn("store i32 1, ptr %a", out)  # uses rewritten to the original

    def test_a_round_trip_through_another_space_is_not_an_identity(self):
        src = module(
            "  %r = addrspacecast ptr addrspace(1) %buf to ptr addrspace(3)\n"
            "  %q = addrspacecast ptr addrspace(3) %r to ptr addrspace(1)\n"
            "  store i32 1, ptr addrspace(1) %q, align 4\n")
        out, changed = process(src)
        self.assertFalse(changed)   # non-generic casts may translate bits: left alone

    def test_a_fold_reaches_uses_behind_a_phi(self):
        out, changed = process(module(
            "  %r = addrspacecast ptr addrspace(1) %buf to ptr addrspace(4)\n"
            "  %q = addrspacecast ptr addrspace(4) %r to ptr addrspace(1)\n"
            "  br label %loop\n"
            "loop:\n"
            "  %p = phi ptr addrspace(1) [ %q, %0 ], [ %q, %loop ]\n"
            "  store i32 1, ptr addrspace(1) %p, align 4\n"
            "  br label %loop\n"))
        self.assertTrue(changed)
        self.assertNotIn("addrspacecast", out)
        self.assertIn("[ %buf, %0 ]", out.replace("]", "]"))  # phi operands rewritten

    def test_a_round_trip_behind_a_gep_keeps_the_cast_barrier(self):
        # Folding %q onto %e (itself a gep) re-forms a gep-of-gep at the use that the cast
        # pair masked; clspv's gepfromgep can find the merged offset unrepresentable
        # (M2V-GIVEUP on uzu's Tile128x128x256 GEMM). The round trip stays.
        src = module(
            "  %e = getelementptr float, ptr addrspace(1) %buf, i64 4\n"
            "  %r = addrspacecast ptr addrspace(1) %e to ptr addrspace(4)\n"
            "  %q = addrspacecast ptr addrspace(4) %r to ptr addrspace(1)\n"
            "  %g = getelementptr float, ptr addrspace(1) %q, i64 1\n"
            "  store i32 1, ptr addrspace(1) %g, align 4\n")
        out, changed = process(src)
        self.assertFalse(changed)
        self.assertIn("addrspacecast", out)

    def test_a_live_single_cast_is_not_touched(self):
        src = module(
            "  %r = addrspacecast ptr addrspace(1) %buf to ptr addrspace(4)\n"
            "  store i32 1, ptr addrspace(4) %r, align 4\n")
        out, changed = process(src)
        self.assertFalse(changed)


class ScopingAndCascade(unittest.TestCase):
    def test_same_names_in_another_function_are_not_confused(self):
        src = (HEAD +
               "  %a = alloca float, align 4\n"
               "  ret void\n"
               "}\n"
               "define spir_kernel void @k2(ptr addrspace(1) %buf) {\n"
               "  %a = alloca float, align 4\n"
               "  %v = load float, ptr %a, align 4\n"
               "  store float %v, ptr addrspace(1) %buf, align 4\n" + TAIL)
        out, changed = process(src)
        self.assertTrue(changed)
        # k's %a is dead; k2's %a is loaded — one alloca must survive, in k2
        self.assertEqual(out.count("alloca"), 1)
        self.assertIn("define spir_kernel void @k2", out)

    def test_a_dead_operand_chain_dies_with_its_store(self):
        out, changed = process(module(
            "  %a = alloca i32, align 4\n"
            "  %x = add i32 1, 2\n"
            "  %y = mul i32 %x, 3\n"
            "  store i32 %y, ptr %a, align 4\n"))
        self.assertTrue(changed)
        # 'add'/'mul' are substrings of 'addrspace'/'multi-line' text; pin the
        # instruction spellings instead of bare op names
        for op in ("alloca", "add i32", "mul i32", "store i32"):
            self.assertNotIn(op, out)

    def test_a_module_without_the_shapes_is_a_no_op(self):
        src = module(
            "  %a = alloca float, align 4\n"
            "  store float 1.000000e+00, ptr %a, align 4\n"
            "  %v = load float, ptr %a, align 4\n"
            "  store float %v, ptr addrspace(1) %buf, align 4\n")
        out, changed = process(src)
        self.assertFalse(changed)
        self.assertEqual(out, src)


class CostBound(unittest.TestCase):
    def test_liveness_runs_once_per_round_not_per_line(self):
        # the dead-code question is asked once per fixpoint round: asking it
        # per right-hand-side line re-walks the whole graph per line (uzu's
        # Gemm_v0 module is ~8k lines; the per-line form exceeded the 300 s
        # sweep timeout there)
        calls = 0
        real = pass_.live_lines

        def counted(*a):
            nonlocal calls
            calls += 1
            return real(*a)

        pass_.live_lines = counted
        try:
            body = "".join("  %%u%d = add i32 %%u%d, 1\n" % (i, i - 1) for i in range(1, 40))
            out, changed = process(module(
                "  %u0 = add i32 1, 2\n" + body +
                "  %a = alloca i32, align 4\n"
                "  store i32 %u39, ptr %a, align 4\n"
                "  %v = load i32, ptr addrspace(1) %buf, align 4\n"
                "  store i32 %v, ptr addrspace(1) %buf, align 4\n"))
        finally:
            pass_.live_lines = real
        self.assertLessEqual(calls, 4, f"live_lines ran {calls} times; once per round is the contract")


if __name__ == "__main__":
    unittest.main()
