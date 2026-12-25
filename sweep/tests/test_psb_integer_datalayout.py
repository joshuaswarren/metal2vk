"""A pointer-containing aggregate GEP must honor LLVM integer ABI alignment."""

import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import psb_ptr_to_int as psb

SPIR64_LAYOUT = "e-p:64:64-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-G1"


def module(layout, middle_members, member):
    return f'''target datalayout = "{layout}"
target triple = "spir64"
%Row = type {{ i8, {middle_members}, ptr addrspace(1) }}

define i64 @offset() {{
  %base = inttoptr i64 0 to ptr
  %p = getelementptr %Row, ptr %base, i64 0, i32 {member}
  %off = ptrtoint ptr %p to i64
  ret i64 %off
}}
'''


def lower(original):
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "input.ll"
        path.write_text(original)
        with patch.object(sys, "argv", ["psb_ptr_to_int.py", str(path)]):
            psb.main()
        return path.read_text()


class IntegerDatalayoutTests(unittest.TestCase):
    def test_wide_integer_without_an_override_uses_largest_listed_width(self):
        for width in ("i96", "i128"):
            with self.subTest(width=width):
                result = lower(module(SPIR64_LAYOUT, width, 2))
                self.assertIn("%p = getelementptr i8, ptr %base, i64 24", result)

    def test_explicit_abi_alignment_wins_over_preferred_alignment(self):
        layout = f"{SPIR64_LAYOUT}-i128:128:256"
        result = lower(module(layout, "i128", 2))
        self.assertIn("%p = getelementptr i8, ptr %base, i64 32", result)
        result = lower(module(f"{SPIR64_LAYOUT}-i24:8:32", "i24", 1))
        self.assertIn("%p = getelementptr i8, ptr %base, i64 1", result)

    def test_struct_member_consumes_its_allocation_size(self):
        # The i24 after i8 starts at byte 4 and occupies four bytes,
        # so the following i8 is at 8, not 7 (the end of the value bytes).
        result = lower(module(SPIR64_LAYOUT, "i24, i8", 2))
        self.assertIn("%p = getelementptr i8, ptr %base, i64 8", result)

    def test_layout_without_i64_override_uses_llvms_default(self):
        result = lower(module("e-p:64:64", "i128", 1))
        self.assertIn("%p = getelementptr i8, ptr %base, i64 4", result)

    def test_opt_agrees_on_original_and_lowered_offsets(self):
        opt = shutil.which("opt-23") or shutil.which("opt")
        if not opt:
            self.skipTest("LLVM opt not installed")
        version = subprocess.check_output([opt, "--version"], text=True, timeout=10)
        match = re.search(r"LLVM version (\d+)", version)
        flags = ["-opaque-pointers"] if match and int(match[1]) < 15 else []
        cases = [
            (SPIR64_LAYOUT, "i128", 24),
            (SPIR64_LAYOUT + "-i128:128", "i128", 32),
            (SPIR64_LAYOUT, "i24, i8", 8),
        ]
        for layout, integer, offset in cases:
            with self.subTest(layout=layout, integer=integer):
                original = module(layout, integer, 2)
                for ir in (original, lower(original)):
                    output = subprocess.check_output(
                        [opt, *flags, "-passes=instcombine", "-S", "-o", "-", "-"],
                        input=ir, text=True, timeout=10,
                    )
                    self.assertRegex(output, rf"\bret i64 {offset}\b")
