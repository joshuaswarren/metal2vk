"""PSB byte GEPs must agree with the LLVM offsets of vector fields."""

import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import psb_ptr_to_int as psb


BASE = "e-p:64:64-p1:64:64-i64:64"
VEC3 = "<3 x float>, i32, ptr addrspace(1)"
CASES = (
    ("default_alignment", BASE, VEC3, "i32 2", 24),
    ("override_uses_exact_width", BASE + "-v128:256", VEC3, "i32 2", 24),
    ("lower_abi", BASE + "-v96:32", VEC3, "i32 2", 16),
    ("higher_abi", BASE + "-v96:256", VEC3, "i32 2", 40),
    ("preferred_not_abi", BASE + "-v96:32:256", VEC3, "i32 2", 16),
    ("array_stride", BASE + "-v96:32", "[3 x <3 x float>], ptr addrspace(1)", "i32 0, i32 2", 24),
    ("packed_mask", BASE, "<24 x i1>, i8, ptr addrspace(1)", "i32 2", 8),
    ("mask_override_width", BASE + "-v24:64", "<24 x i1>, i8, ptr addrspace(1)", "i32 2", 16),
    ("vector_lane_stride", BASE + "-i32:128-v96:32", "<3 x i32>, ptr addrspace(1)", "i32 0, i32 2", 8),
)


def module(layout, members, tail):
    return f'''target datalayout = "{layout}"
%Row = type {{ {members} }}

define i64 @offset() {{
  %base = inttoptr i64 0 to ptr addrspace(1)
  %field = getelementptr %Row, ptr addrspace(1) %base, i32 0, {tail}
  %off = ptrtoint ptr addrspace(1) %field to i64
  ret i64 %off
}}
'''


def lower(original, members):
    lines, changed = psb.flatten_geps(original.splitlines(keepends=True), {"Row": f"{{ {members} }}"})
    return "".join(lines), changed


class VectorDatalayoutTests(unittest.TestCase):
    def test_lowered_byte_geps_use_vector_abi_and_storage_size(self):
        for case, layout, members, tail, offset in CASES:
            with self.subTest(case=case):
                output, changed = lower(module(layout, members, tail), members)
                self.assertEqual(changed, 1)
                self.assertIn(f"%field = getelementptr i8, ptr addrspace(1) %base, i64 {offset}\n", output)

    def test_dynamic_array_stride_uses_vector_abi(self):
        members = "[3 x <3 x float>], ptr addrspace(1)"
        ir = module(BASE + "-v96:32", members, "i32 0, i32 %slot").replace("@offset()", "@offset(i32 %slot)")
        output, changed = lower(ir, members)
        self.assertEqual(changed, 1)
        self.assertRegex(output, r"\bmul i64 %\w+, 12\n")

    def test_llvm_opt_agrees_on_original_and_rewritten_offsets(self):
        opt = shutil.which("opt-23") or shutil.which("opt")
        if not opt:
            self.skipTest("LLVM opt not installed")
        version = subprocess.check_output([opt, "--version"], text=True, timeout=10)
        match = re.search(r"LLVM version (\d+)", version)
        flags = ["-opaque-pointers"] if match and int(match[1]) < 15 else []
        for case, layout, members, tail, offset in CASES:
            original = module(layout, members, tail)
            for variant, ir in (("original", original), ("lowered", lower(original, members)[0])):
                with self.subTest(case=case, variant=variant):
                    output = subprocess.check_output([opt, *flags, "-passes=instcombine", "-S", "-o", "-", "-"],
                                                     input=ir, text=True, timeout=10)
                    self.assertRegex(output, rf"\bret i64 {offset}\b")


if __name__ == "__main__":
    unittest.main()
