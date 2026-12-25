"""psb_ptr_to_int byte-GEP offsets must honor alignment and LLVM index semantics."""
import importlib.util
import pathlib
import re
import shutil
import subprocess
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("psb", HERE.parent / "psb_ptr_to_int.py")
psb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(psb)


class StructMemberOffsetTest(unittest.TestCase):
    """A GEP member index into a struct becomes a constant byte offset. That
    offset must be the member's real position — aligned to the member's own
    alignment after the previous member's end — or the flattened byte GEP
    reads the wrong bytes of a pointer-member struct, which is exactly the
    kind this pass exists to rewrite (a wrong offset is a valid module that
    reads the wrong address, not a loud failure)."""

    def test_member_after_smaller_aligned_member(self):
        # {i32, i8, ptr}: the pointer sits at byte 8, not at byte 5 (the raw
        # end of the i8). Before the fix the offset walk never applied the
        # member's own alignment, so the byte GEP read bytes 5..12 — the i8,
        # padding, and the pointer's low three bytes.
        types = {"S": "{i32, i8, ptr addrspace(1)}"}
        self.assertEqual(
            psb.gep_offset("%S", [("i64", "0"), ("i32", "2")], types),
            (8, []))

    def test_pointer_after_single_byte_member(self):
        types = {"T": "{i8, ptr addrspace(1)}"}
        self.assertEqual(
            psb.gep_offset("%T", [("i64", "0"), ("i32", "1")], types),
            (8, []))

    def test_first_member_and_uniform_struct_stay(self):
        types = {"U": "{ptr addrspace(1), i8}",
                 "V": "{ptr addrspace(1), ptr addrspace(1)}"}
        self.assertEqual(
            psb.gep_offset("%U", [("i64", "0"), ("i32", "0")], types),
            (0, []))
        self.assertEqual(
            psb.gep_offset("%U", [("i64", "0"), ("i32", "1")], types),
            (8, []))
        self.assertEqual(
            psb.gep_offset("%V", [("i64", "0"), ("i32", "1")], types),
            (8, []))

class LayoutTest(unittest.TestCase):
    def test_odd_width_integers_align_to_the_next_power_of_two(self):
        # An LLVM alignment is a power of two: i24 packs 3-byte values at
        # 4-byte alignment, i48 6-byte values at 8 — not 3 and 6.
        self.assertEqual(psb.layout("i24", {}), (3, 4))
        self.assertEqual(psb.layout("i48", {}), (6, 8))
        self.assertEqual(psb.layout("i64", {}), (8, 8))
        self.assertIsNone(psb.layout("i23", {}))

    def test_array_stride_uses_the_element_alignment(self):
        self.assertEqual(psb.layout("[4 x i24]", {}), (16, 4))


class GepBoundTest(unittest.TestCase):
    TYPES = {"Row": "{ i8, ptr addrspace(1), i32 }"}

    def test_member_index_past_the_struct_declines(self):
        # members[9] must decline, not raise IndexError mid-pass.
        self.assertIsNone(
            psb.gep_offset("%Row", [("i64", "0"), ("i32", "9")], self.TYPES))


class GepIndexWidthTest(unittest.TestCase):
    ROW = "{ [3 x ptr addrspace(1)], i64 }"
    # One %Row occupies 32 bytes and each pointer in member 0 occupies 8.
    CASES = (
        ("i8 255", -32),
        ("i8 -1", -32),
        ("i128 18446744073709551618", 64),
        ("i64 9223372036854775807", -32),
        ("i32 1, i32 0, i8 255", 24),
    )

    def module(self, indices, params=""):
        return f'''target datalayout = "e-p:64:64-p1:64:64-i64:64"
%Row = type {self.ROW}

define i64 @offset({params}) {{
  %base = inttoptr i64 0 to ptr addrspace(1)
  %field = getelementptr %Row, ptr addrspace(1) %base, {indices}
  %off = ptrtoint ptr addrspace(1) %field to i64
  ret i64 %off
}}
'''

    def lower(self, ir):
        lines, changed = psb.flatten_geps(ir.splitlines(keepends=True), {"Row": self.ROW})
        self.assertEqual(changed, 1)
        return "".join(lines)

    def test_constant_indices_use_signed_width_and_wrapping_offset(self):
        for indices, offset in self.CASES:
            with self.subTest(indices=indices):
                result = self.lower(self.module(indices))
                self.assertIn(f"%field = getelementptr i8, ptr addrspace(1) %base, i64 {offset}\n", result)

    def test_dynamic_index_casts_to_i64_before_scaling(self):
        for index_type, cast in (("i16", "sext"), ("i64", None), ("i128", "trunc")):
            with self.subTest(index_type=index_type):
                result = self.lower(self.module(f"{index_type} %slot", f"{index_type} %slot"))
                if cast:
                    self.assertIn(f"%psbg1 = {cast} {index_type} %slot to i64\n", result)
                    self.assertIn("%psbg2 = mul i64 %psbg1, 32\n", result)
                else:
                    self.assertNotRegex(result, r"\b(?:sext|trunc)\b")
                    self.assertIn("%psbg1 = mul i64 %slot, 32\n", result)

    def test_mixed_wide_dynamic_index_with_negative_member_element(self):
        ir = self.module("i128 %slot, i32 0, i8 255", "i128 %slot")
        result = self.lower(ir)
        self.assertIn("%psbg1 = trunc i128 %slot to i64\n", result)
        self.assertIn("%psbg2 = mul i64 %psbg1, 32\n", result)
        self.assertIn("%psbg3 = add i64 %psbg2, -8\n", result)

    def test_llvm_agrees_on_original_and_lowered_offsets(self):
        opt = shutil.which("opt-23") or shutil.which("opt")
        if not opt:
            self.skipTest("LLVM opt not installed")
        version = subprocess.check_output([opt, "--version"], text=True, timeout=10)
        match = re.search(r"LLVM version (\d+)", version)
        flags = ["-opaque-pointers"] if match and int(match[1]) < 15 else []
        for indices, offset in self.CASES:
            original = self.module(indices)
            for variant, ir in (("original", original), ("lowered", self.lower(original))):
                with self.subTest(indices=indices, variant=variant):
                    output = subprocess.check_output(
                        [opt, *flags, "-passes=instcombine", "-S", "-o", "-", "-"],
                        input=ir, text=True, timeout=10)
                    self.assertRegex(output, rf"\bret i64 {offset}\b")
        wide = self.lower(self.module("i128 %slot", "i128 %slot"))
        subprocess.run([opt, *flags, "-passes=verify", "-disable-output", "-"],
                       input=wide, text=True, check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
