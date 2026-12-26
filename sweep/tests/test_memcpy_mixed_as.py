"""sweep/memcpy_mixed_as.py --ptr-copies claims no more alignment than the call gave.

The pointer-copy expansion used to emit `align 8` on every load and store it made. The
align attribute of each memcpy operand is what the address provably has: a copy of
pointer bytes out of a packed field or a `char` staging buffer declares align 1 or 4,
and an `align 8` load on such an address is an over-aligned access - undefined in LLVM
and a misaligned device-memory read in the SPIR-V clspv emits. The emitted accesses now
cap each side's claim at its declared alignment (an operand with no align attribute
promises 1), still copying one pointer-sized chunk per load/store pair.
"""
import importlib.util
import os
import pathlib
import shutil
import subprocess
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("memcpy_mixed_as", HERE.parent / "memcpy_mixed_as.py")
pass_ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pass_)

HEAD = """target triple = "spir64-unknown-unknown"
target datalayout = "e-p:64:64-G1"

define spir_kernel void @cp(ptr addrspace(1) %g, ptr addrspace(3) %t) {
"""

TAIL = """  ret void
}
"""


def module(call):
    return HEAD + call + TAIL


def typed_module(call, src="i32", dst="i32", other_uses=""):
    # These GEPs establish the storage views before memcpy lowering.
    return module(
        f"  %gw = getelementptr {src}, ptr addrspace(1) %g, i64 0\n"
        f"  %tw = getelementptr {dst}, ptr addrspace(3) %t, i64 0\n"
        + other_uses + call.replace("%g,", "%gw,").replace("%t,", "%tw,"))


class PtrCopies(unittest.TestCase):
    def test_each_side_claims_only_its_declared_alignment(self):
        out, changed = pass_.expand(module(
            "  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 4 %t, "
            "ptr addrspace(1) align 1 %g, i64 16, i1 false)\n"), True)
        self.assertTrue(changed)
        self.assertIn("load ptr addrspace(1), ptr addrspace(1) %g, align 1\n", out)
        self.assertIn("store ptr addrspace(1) %mcp", out)
        self.assertIn(", ptr addrspace(3) %t, align 4\n", out)
        self.assertNotIn("align 8", out)

    def test_an_aligned_copy_still_claims_the_pointer_width(self):
        out, changed = pass_.expand(module(
            "  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 8 %t, "
            "ptr addrspace(1) align 8 %g, i64 24, i1 false)\n"), True)
        self.assertTrue(changed)
        self.assertEqual(out.count("load ptr addrspace(1)"), 3)
        self.assertIn(", align 8\n", out)
        # later chunks step through i8 GEPs at pointer-sized offsets
        self.assertIn("getelementptr i8, ptr addrspace(1) %g, i64 8\n", out)
        self.assertIn("getelementptr i8, ptr addrspace(3) %t, i64 16\n", out)

    def test_an_operand_without_an_align_attribute_promises_1(self):
        out, changed = pass_.expand(module(
            "  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) %t, "
            "ptr addrspace(1) align 8 %g, i64 8, i1 false)\n"), True)
        self.assertTrue(changed)
        self.assertIn("load ptr addrspace(1), ptr addrspace(1) %g, align 8\n", out)
        # the expansion allocates a gep slot name per chunk before the access pair,
        # so a one-chunk copy names its first access %mcp2
        self.assertRegex(out, r"store ptr addrspace\(1\) %mcp\d+, ptr addrspace\(3\) %t, align 1\n")


class ByteCopies(unittest.TestCase):
    def test_a_copy_short_of_a_pointer_uses_aligned_words(self):
        out, changed = pass_.expand(typed_module(
            "  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 4 %t, "
            "ptr addrspace(1) align 4 %g, i64 12, i1 false)\n"), True)
        self.assertTrue(changed)
        self.assertNotIn("load ptr", out)
        self.assertNotIn("load i8", out)
        self.assertEqual(out.count("load i32"), 3)
        self.assertEqual(out.count("store i32"), 3)

    def test_an_unaligned_copy_goes_byte_wise(self):
        out, changed = pass_.expand(module(
            "  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 1 %t, "
            "ptr addrspace(1) align 4 %g, i64 12, i1 false)\n"), True)
        self.assertTrue(changed)
        self.assertNotIn("load ptr", out)
        self.assertNotIn("load i32", out)
        self.assertEqual(out.count("load i8"), 12)
        self.assertEqual(out.count("store i8"), 12)

    def test_a_32_bit_module_copies_4_byte_pointers(self):
        out, changed = pass_.expand(module(
            "  call void @llvm.memcpy.p3.p1.i32(ptr addrspace(3) align 8 %t, "
            "ptr addrspace(1) align 8 %g, i32 16, i1 false)\n").replace(
            '"spir64-unknown-unknown"', '"spir-unknown-unknown"').replace(
            '"e-p:64:64-G1"', '"e-p:32:32-G1"'), True)
        self.assertTrue(changed)
        # the pointer width caps the declared alignment: align 8 on a 32-bit
        # module is still a 4-byte-aligned access
        self.assertEqual(out.count("load ptr addrspace(1), ptr addrspace(1) %g, align 4"), 1)
        self.assertEqual(out.count("load ptr addrspace(1)"), 4)
        self.assertNotIn("align 8", out)

    def test_without_ptr_copies_aligned_copies_use_i32_words(self):
        out, changed = pass_.expand(typed_module(
            "  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 8 %t, "
            "ptr addrspace(1) align 8 %g, i64 16, i1 false)\n"), False)
        self.assertTrue(changed)
        self.assertNotIn("load ptr", out)
        self.assertNotIn("load i8", out)
        self.assertEqual(out.count("load i32"), 4)
        self.assertEqual(out.count("store i32"), 4)

    def test_a_volatile_copy_expands_to_volatile_accesses(self):
        # `i1 true` used to read as non-volatile (the operand was compared to
        # "true" whole), so a volatile copy came out as plain accesses that
        # later passes could fold or reorder
        out, changed = pass_.expand(module(
            "  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 4 %t, "
            "ptr addrspace(1) align 4 %g, i64 12, i1 true)\n"), True)
        self.assertTrue(changed)
        self.assertEqual(out.count("load volatile i8"), 12)
        self.assertEqual(out.count("load volatile "), 12)   # every load
        self.assertEqual(out.count("store volatile "), 12)  # every store
        self.assertNotIn(", volatile", out)  # the qualifier is not a trailing attribute

    def test_a_volatile_pointer_copy_stays_volatile(self):
        out, changed = pass_.expand(module(
            "  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 8 %t, "
            "ptr addrspace(1) align 8 %g, i64 16, i1 true)\n"), True)
        self.assertTrue(changed)
        self.assertEqual(out.count("load volatile ptr addrspace(1)"), 2)
        self.assertEqual(out.count("load volatile "), 2)
        self.assertEqual(out.count("store volatile "), 2)
        self.assertNotIn(", volatile", out)

    def test_same_address_space_is_left_for_clspv(self):
        call = ("  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 8 %g, "
                "ptr addrspace(1) align 8 %t, i64 16, i1 false)\n")
        out, changed = pass_.expand(module(call), True)
        self.assertFalse(changed)
        self.assertIn(call, out)

    def test_a_module_without_the_shape_is_untouched(self):
        out, changed = pass_.expand(HEAD + TAIL, True)
        self.assertFalse(changed)
        self.assertEqual(out, HEAD + TAIL)


class Bounds(unittest.TestCase):
    def test_a_copy_bigger_than_the_cap_is_left_for_clspv(self):
        # the expansion writes one instruction per byte; a giant copy would be a
        # billion-line file, so the pass leaves it for clspv to report
        call = ("  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 4 %t, "
                f"ptr addrspace(1) align 4 %g, i64 {pass_.MAX_BYTES + 8}, i1 false)\n")
        for ptr_mode in (False, True):
            with self.subTest(ptr_mode=ptr_mode):
                out, changed = pass_.expand(module(call), ptr_mode)
                self.assertFalse(changed)
                self.assertIn(call, out)

    def test_the_cap_itself_still_expands(self):
        call = ("  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 4 %t, "
                f"ptr addrspace(1) align 4 %g, i64 {pass_.MAX_BYTES}, i1 false)\n")
        out, changed = pass_.expand(module(call), True)
        self.assertTrue(changed)
        self.assertEqual(out.count("load ptr addrspace(1)"), pass_.MAX_BYTES // 8)

    def test_names_skip_the_ones_the_module_already_has(self):
        # a second run, or a file that already carries %mcpN, must not define a name twice
        text = HEAD + "  %mcp7 = add i32 4, 4\n" + "  call void @llvm.memcpy.p3.p1.i64(" \
            "ptr addrspace(3) align 4 %t, ptr addrspace(1) align 4 %g, i64 4, i1 false)\n" + TAIL
        out, changed = pass_.expand(text, True)
        self.assertTrue(changed)
        self.assertIn("%mcp8 = load i8", out)
        self.assertNotRegex(out, r"%mcp[1-6][^0-9]")


class WideAlignedCopies(unittest.TestCase):
    def test_64_byte_aligned_integer_copy_uses_sixteen_word_pairs(self):
        out, changed = pass_.expand(typed_module(
            "  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 16 %t, "
            "ptr addrspace(1) align 16 %g, i64 64, i1 false)\n"), False)
        self.assertTrue(changed)
        self.assertEqual(out.count("load i32, ptr addrspace(1)"), 16)
        self.assertEqual(out.count("store i32 "), 16)
        self.assertEqual(out.count("getelementptr i32"), 32)  # two original, thirty generated
        self.assertIn("getelementptr i32, ptr addrspace(1) %gw, i64 15", out)
        self.assertNotIn("load i8", out)
        # Every load still precedes every store (overlap-safe order).
        self.assertLess(out.rfind("load i32"), out.find("store i32"))

    def test_partial_word_copy_uses_the_legacy_byte_path(self):
        out, changed = pass_.expand(typed_module(
            "  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 4 %t, "
            "ptr addrspace(1) align 4 %g, i64 15, i1 false)\n"), False)
        self.assertTrue(changed)
        self.assertEqual(out.count("load i8,"), 15)
        self.assertEqual(out.count("store i8 "), 15)
        self.assertNotIn("load i32,", out)
        self.assertNotIn("load i16,", out)
        self.assertIn("i64 14\n", out)

    def test_2_byte_alignment_uses_i16_for_matching_halfwords(self):
        out, changed = pass_.expand(typed_module(
            "  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 2 %t, "
            "ptr addrspace(1) align 8 %g, i64 10, i1 false)\n", src="i16", dst="i16"), False)
        self.assertTrue(changed)
        self.assertEqual(out.count("load i16,"), 5)
        self.assertEqual(out.count("store i16 "), 5)
        self.assertNotIn("load i32", out)
        self.assertNotIn("align 4", out)
        self.assertNotIn("align 8", out)

    def test_omitted_align_attribute_stays_byte_wise(self):
        out, changed = pass_.expand(module(
            "  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) %t, "
            "ptr addrspace(1) align 8 %g, i64 8, i1 false)\n"), False)
        self.assertTrue(changed)
        self.assertEqual(out.count("load i8,"), 8)
        self.assertNotIn("load i32", out)
        self.assertNotIn("load i16", out)

    def test_opt_verifies_typed_words_and_byte_tail_fallback(self):
        opt = os.environ.get("OPT") or shutil.which("opt")
        if not opt or not (os.path.isabs(opt) and os.path.exists(opt) or shutil.which(opt)):
            self.skipTest("opt not available")
        for size in (16, 19):
            with self.subTest(size=size):
                ir = typed_module(
                    "  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 8 %t, "
                    f"ptr addrspace(1) align 8 %g, i64 {size}, i1 false)\n")
                out, changed = pass_.expand(ir, False)
                self.assertTrue(changed)
                r = subprocess.run([opt, "-passes=verify", "-disable-output"], input=out,
                                   text=True, capture_output=True)
                self.assertEqual(r.returncode, 0, r.stderr)

    def test_volatile_copy_keeps_its_qualifier_when_expanded(self):
        ir = module(
            "  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 4 %t, "
            "ptr addrspace(1) align 4 %g, i64 32, i1 true)\n")
        for ptr_mode, ty, count in ((False, "i8", 32), (True, "ptr addrspace(1)", 4)):
            with self.subTest(ptr_mode=ptr_mode):
                out, changed = pass_.expand(ir, ptr_mode)
                self.assertTrue(changed)
                self.assertEqual(out.count(f"load volatile {ty},"), count)
                self.assertEqual(out.count(f"store volatile {ty} "), count)
                self.assertNotIn("call void @llvm.memcpy", out)

    def test_large_volatile_copy_preserves_all_legacy_volatile_accesses(self):
        # Above the reverted 512-byte cutoff, still lower the mixed-AS
        # intrinsic and keep every access volatile, even with typed operands.
        raw = ("  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 16 %t, "
               "ptr addrspace(1) align 16 %g, i64 516, i1 true)\n")
        out, changed = pass_.expand(typed_module(raw), False)
        self.assertTrue(changed)
        self.assertEqual(out.count("load volatile i8,"), 516)
        self.assertEqual(out.count("store volatile i8 "), 516)
        self.assertLess(out.rfind("load volatile"), out.find("store volatile"))
        self.assertNotIn("call void @llvm.memcpy", out)
        self.assertNotIn("load volatile i32", out)

    def test_large_nonvolatile_copy_widens_only_with_a_proven_integer_view(self):
        raw = ("  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 16 %t, "
               "ptr addrspace(1) align 16 %g, i64 4096, i1 false)\n")
        for ir, ty, count in ((typed_module(raw), "i32", 1024), (module(raw), "i8", 4096)):
            with self.subTest(ty=ty):
                out, changed = pass_.expand(ir, False)
                self.assertTrue(changed)
                self.assertEqual(out.count(f"load {ty},"), count)
                self.assertEqual(out.count(f"store {ty} "), count)
                self.assertNotIn("call void @llvm.memcpy", out)

    def test_complex64_struct_copy_does_not_introduce_integer_type_punning(self):
        # The sv2_Selectcomplex64 layout: device complex_t -> private
        # complex_t, with two 32-bit float fields and 4-byte alignment.
        ir = "%struct.complex_t = type { float, float }\n" + module(
            "  %tmp = alloca %struct.complex_t, align 4\n"
            "  %in = getelementptr inbounds %struct.complex_t, ptr addrspace(1) %g, i64 1\n"
            "  call void @llvm.memcpy.p0.p1.i64(ptr align 4 %tmp, "
            "ptr addrspace(1) align 4 %in, i64 8, i1 false)\n"
            "  %imag = getelementptr inbounds %struct.complex_t, ptr %tmp, i32 0, i32 1\n"
            "  %value = load float, ptr %imag, align 4\n")
        out, changed = pass_.expand(ir, False)
        self.assertTrue(changed)
        self.assertIn("%struct.complex_t = type { float, float }", out)
        self.assertEqual(out.count("load i8,"), 8)
        self.assertEqual(out.count("store i8 "), 8)
        self.assertNotIn("load i32,", out)
        self.assertNotIn("store i32 ", out)
        self.assertNotIn("call void @llvm.memcpy", out)

    def test_mismatched_and_punned_views_do_not_widen(self):
        raw = ("  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 4 %t, "
               "ptr addrspace(1) align 4 %g, i64 8, i1 false)\n")
        for ir in (typed_module(raw, dst="i16"),
                   typed_module(raw, other_uses="  %f = load float, ptr addrspace(1) %g, align 4\n"),
                   typed_module(raw, other_uses="  call void @escape(ptr addrspace(1) %gw)\n")):
            with self.subTest(ir=ir):
                out, changed = pass_.expand(ir, False)
                self.assertTrue(changed)
                self.assertEqual(out.count("load i8,"), 8)
                self.assertEqual(out.count("store i8 "), 8)
                self.assertNotIn("load i32,", out)


if __name__ == "__main__":
    unittest.main()
