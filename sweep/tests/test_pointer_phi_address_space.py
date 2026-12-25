"""The pointer phi's address space, not p0, controls byte-index arithmetic."""

import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pointer_phi_to_index as lowering


def module(layout, space=1, start=1):
    addrspace = f"addrspace({space}) " if space else ""
    ptr = f"ptr {addrspace}".strip()
    # An external declaration lets LLVM reason about the object without any
    # allocation or device execution. The loop returns its second pointer.
    return f'''target datalayout = "{layout}"
@grid = external {addrspace}global [4294967296 x i8]

define {ptr} @walk() {{
entry:
  %start = getelementptr inbounds i8, {ptr} @grid, i32 {start}
  br label %loop
loop:
  %p = phi {ptr} [ %start, %entry ], [ %next, %loop ]
  %i = phi i32 [ 0, %entry ], [ %j, %loop ]
  %next = getelementptr inbounds i8, {ptr} %p, i32 2
  %j = add i32 %i, 1
  %again = icmp ult i32 %j, 2
  br i1 %again, label %loop, label %done
done:
  ret {ptr} %p
}}
'''


def lower(source):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "kernel.ll"
        path.write_text(source)
        with patch.object(sys, "argv", ["pointer_phi_to_index.py", str(path)]):
            lowering.main()
        return path.read_text()


class PointerAddressSpaceTests(unittest.TestCase):
    def test_device_address_space_can_have_wider_indices_than_private(self):
        out = lower(module("e-p:32:32-p1:64:64", start=2147483646))
        self.assertRegex(out, r"phi i64 \[ 2147483646, %entry \]")
        self.assertRegex(out, r"add i64 %m2v\.p\.idx, 2\b")
        self.assertNotIn("phi ptr", out)

    def test_explicit_index_width_is_distinct_from_pointer_size(self):
        out = lower(module("e-p:64:64-p1:64:64:64:32"))
        self.assertIn("phi i32 [ 1, %entry ]", out)
        self.assertRegex(out, r"add i32 %m2v\.p\.idx, 2\b")

    def test_unlisted_address_space_inherits_the_default(self):
        self.assertIn("phi i32 [ 1, %entry ]", lower(module("e-p0:32:32-p3:64:64")))
        self.assertIn("phi i64 [ 1, %entry ]", lower(module("e-p3:32:32")))
        self.assertIn("phi i32 [ 1, %entry ]", lower(module("e-p0:32:32-p1:64:64", space=0)))

    def test_an_unimplemented_index_width_leaves_the_phi_unchanged(self):
        original = module("e-p:64:64-p1:64:64:64:16")
        self.assertEqual(lower(original), original)

    def test_llvm_agrees_on_the_address_past_the_signed_i32_boundary(self):
        opt = shutil.which("opt-23") or shutil.which("opt")
        if opt is None:
            self.skipTest("LLVM opt not installed")
        version = subprocess.check_output([opt, "--version"], text=True, timeout=10)
        major = re.search(r"LLVM version (\d+)", version)
        flags = ["-opaque-pointers"] if major and int(major[1]) < 15 else []
        original = module("e-p:32:32-p1:64:64", start=2147483646)
        for case, ir in (("original", original), ("lowered", lower(original))):
            with self.subTest(case=case):
                out = subprocess.check_output([opt, *flags, "-O2", "-S", "-o", "-", "-"],
                                              input=ir, text=True, timeout=10)
                self.assertRegex(out, r"ret ptr addrspace\(1\) [^\n]+\bi64 2147483648\b")


if __name__ == "__main__":
    unittest.main()
