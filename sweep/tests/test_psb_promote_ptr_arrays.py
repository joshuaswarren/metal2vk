"""Unhandled consumers must decline a pointer array, not corrupt the module."""
import importlib.util
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("psb", HERE.parent / "psb_promote_ptr_arrays.py")
psb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(psb)

BASE = """\
target datalayout = "e-p:64:64:64:64"

define i64 @use(i64 %i) {
  %arr = alloca [4 x ptr addrspace(1)], align 8
  %c = addrspacecast ptr %arr to ptr addrspace(4)
  %g = getelementptr inbounds [4 x ptr addrspace(1)], ptr addrspace(4) %c, i64 0, i64 %i
  %l = load ptr addrspace(1), ptr addrspace(4) %g, align 8
  %v = ptrtoint ptr addrspace(1) %l to i64
  ret i64 %v
}
"""


def rewrite(source):
    return psb.rewrite_function(source.splitlines(keepends=True))


class DeclineUnmanagedConsumersTest(unittest.TestCase):
    """Every consumer shape the pass cannot rewrite must leave the module untouched:
    the alloca, cast and geps are dropped when the array is demoted, so a surviving
    reference to any of them would be left dangling."""

    def test_dynamic_load_promotes(self):
        lines, count = rewrite(BASE)
        self.assertEqual(count, 2)  # the alloca demotion and the dynamic load
        text = "".join(lines)
        self.assertNotIn("%arr = alloca", text)
        self.assertIn("inttoptr i64 %psb", text)

    def test_dynamic_store_declines(self):
        # Documented as declined: the gep is dropped when the array is demoted,
        # so a store through it would be left pointing at a name that no longer
        # exists.
        source = BASE.replace(
            "  %l = load", "  store ptr addrspace(1) null, ptr %g, align 8\n  %l = load", 1)
        lines, count = rewrite(source)
        self.assertEqual(count, 0)
        self.assertEqual("".join(lines), source)

    def test_store_value_naming_a_gep_declines(self):
        source = BASE.replace(
            "  %l = load", "  store ptr addrspace(1) %g, ptr %arr, align 8\n  %l = load", 1)
        lines, count = rewrite(source)
        self.assertEqual(count, 0)
        self.assertEqual("".join(lines), source)

    def test_lifetime_markers_on_the_array_decline(self):
        source = BASE.replace("  %c =", "  call void @llvm.lifetime.start.p0(i64 32, ptr %arr)\n  %c =", 1)
        source = source.replace("  %v =", "  call void @llvm.lifetime.end.p0(i64 32, ptr %arr)\n  %v =", 1)
        lines, count = rewrite(source)
        self.assertEqual(count, 0)
        self.assertEqual("".join(lines), source)

    def test_call_argument_on_the_array_declines(self):
        source = BASE.replace("  %v =", "  call void @escape(ptr %arr)\n  %v =", 1)
        lines, count = rewrite(source)
        self.assertEqual(count, 0)
        self.assertEqual("".join(lines), source)

    def test_foreign_gep_on_the_array_declines(self):
        source = BASE.replace("  %v =", "  %e = getelementptr i8, ptr %arr, i64 0\n  %v =", 1)
        lines, count = rewrite(source)
        self.assertEqual(count, 0)
        self.assertEqual("".join(lines), source)

    def test_out_of_range_constant_gep_declines(self):
        # The demotion emits one i64 alloca per slot; a constant index at or past
        # the array bound has no slot, so rewriting its store would leave a name
        # that was never defined. The whole array stays for clspv.
        source = BASE.replace(
            "  %c =",
            "  %g5 = getelementptr ptr addrspace(1), ptr %arr, i64 5\n"
            "  store ptr addrspace(1) null, ptr %g5, align 8\n"
            "  %c =", 1)
        lines, count = rewrite(source)
        self.assertEqual(count, 0)
        self.assertEqual("".join(lines), source)

    def test_one_past_the_end_constant_gep_declines(self):
        # index == bound is already out of range: [4 x] holds slots 0..3
        source = BASE.replace(
            "  %c =",
            "  %g4 = getelementptr ptr addrspace(1), ptr %arr, i64 4\n"
            "  store ptr addrspace(1) null, ptr %g4, align 8\n"
            "  %c =", 1)
        lines, count = rewrite(source)
        self.assertEqual(count, 0)
        self.assertEqual("".join(lines), source)

    def test_in_range_constant_gep_promotes(self):
        source = BASE.replace(
            "  %c =",
            "  %g1 = getelementptr ptr addrspace(1), ptr %arr, i64 1\n"
            "  store ptr addrspace(1) null, ptr %g1, align 8\n"
            "  %c =", 1)
        lines, count = rewrite(source)
        text = "".join(lines)
        self.assertEqual(count, 3)  # alloca demotion, slot store, dynamic load
        self.assertNotIn("%g1", text)
        self.assertIn("store i64 0, ptr %psbarr.s1, align 8", text)
        self.assertIn("inttoptr i64 %psb", text)


class SlotBoundsTest(unittest.TestCase):
    """An index outside the array must not produce a dangling slot name (static
    gep) or a wrong live pointer (dynamic gep): the source had undefined
    behaviour, so the demotion declines the former and yields null for the
    latter, exactly as the module docstring promises."""

    def test_static_gep_beyond_the_array_declines(self):
        # %p addresses slot 5 of a 4-slot array; rewriting its store would aim
        # at %psb<arr>.s5, a slot alloca the demotion never creates. The whole
        # array must be left for clspv to fail visibly.
        source = BASE.replace(
            "  %c = addrspacecast",
            "  %p = getelementptr inbounds ptr addrspace(1), ptr %arr, i64 5\n"
            "  store ptr addrspace(1) null, ptr %p, align 8\n"
            "  %c = addrspacecast", 1)
        lines, count = rewrite(source)
        self.assertEqual(count, 0)
        self.assertEqual("".join(lines), source)

    def test_static_gep_at_the_last_slot_still_promotes(self):
        source = BASE.replace(
            "  %c = addrspacecast",
            "  %p = getelementptr inbounds ptr addrspace(1), ptr %arr, i64 3\n"
            "  store ptr addrspace(1) null, ptr %p, align 8\n"
            "  %c = addrspacecast", 1)
        lines, count = rewrite(source)
        self.assertEqual(count, 3)  # alloca demotion, the slot-3 store, the dynamic load
        self.assertIn("store i64 0, ptr %psbarr.s3", "".join(lines))

    def test_out_of_range_dynamic_index_yields_null_not_the_last_slot(self):
        lines, count = rewrite(BASE)
        self.assertEqual(count, 2)
        text = "".join(lines)
        # the fallback is a loaded always-zero slot (%psbarr.s4), and every
        # real slot including the last is compared explicitly — before the fix
        # the fallback was the last slot's pointer, so an index >= 4 read the
        # wrong row's address. The zero must be a load, not a literal i64 0:
        # clspv folds the constant arm into OpConstantNull on a
        # PhysicalStorageBuffer pointer, which spirv-val rejects.
        self.assertIn("%psbarr.s4 = alloca i64", text)
        # volatile, so the load of the stored 0 cannot fold back to a
        # literal i64 0 and reintroduce the constant-null the load exists to avoid
        self.assertIn("%psb5 = load volatile i64, ptr %psbarr.s4", text)
        self.assertIn("select i1 %psb6c, i64 %psb4, i64 %psb5", text)
        self.assertIn("icmp eq i64 %i, 3", text)
        self.assertIn("icmp eq i64 %i, 0", text)

    def test_single_slot_dynamic_index_compares_zero(self):
        source = BASE.replace("[4 x ptr addrspace(1)]", "[1 x ptr addrspace(1)]")
        lines, count = rewrite(source)
        self.assertEqual(count, 2)
        text = "".join(lines)
        self.assertIn("icmp eq i64 %i, 0", text)
        self.assertIn("select i1 %psb3c, i64 %psb1, i64 %psb2", text)

    def test_a_module_already_using_the_psb_namespace_is_left_untouched(self):
        # The demotion invents %psb<array>.s<j> slots and %psbi<n> temporaries;
        # a module that already carries such a name would get a duplicate SSA
        # definition. The function declines instead.
        source = BASE.replace("define i64 @use(i64 %i) {",
                              "define i64 @use(i64 %i) {\n  %psbfoo.s0 = alloca i64, align 8")
        lines, count = rewrite(source)
        self.assertEqual(count, 0)
        self.assertEqual(lines, source.splitlines(keepends=True))

    def test_an_array_named_in_the_psb_namespace_declines(self):
        source = BASE.replace("%arr", "%psbarr")
        lines, count = rewrite(source)
        self.assertEqual(count, 0)
        self.assertIn("%psbarr = alloca", "".join(lines))


if __name__ == "__main__":
    unittest.main()

    def test_a_module_already_using_the_psb_namespace_is_left_untouched(self):
        # The demotion invents %psb<array>.s<j> slots and %psbi<n> temporaries;
        # a module that already carries such a name would get a duplicate SSA
        # definition. The function declines instead.
        source = BASE.replace("define i64 @use(i64 %i) {",
                              "define i64 @use(i64 %i) {\n  %psbfoo.s0 = alloca i64, align 8")
        lines, count = rewrite(source)
        self.assertEqual(count, 0)
        self.assertEqual(lines, source.splitlines(keepends=True))

    def test_an_array_named_in_the_psb_namespace_declines(self):
        source = BASE.replace("%arr", "%psbarr")
        lines, count = rewrite(source)
        self.assertEqual(count, 0)
        self.assertIn("%psbarr = alloca", "".join(lines))
