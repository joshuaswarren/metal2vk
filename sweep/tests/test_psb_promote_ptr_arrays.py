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


if __name__ == "__main__":
    unittest.main()
