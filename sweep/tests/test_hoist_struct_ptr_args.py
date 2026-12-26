"""hoist_struct_ptr_args end-to-end on minimal modules: a gep+load of a
pointer member becomes a trailing kernel argument, the struct's dead pointer
member is retyped to the datalayout width, called functions and unhandled
shapes are left alone. Pure text; no compiler, no GPU."""

import contextlib
import importlib.util
import io
import pathlib
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "hoist_struct_ptr_args", HERE.parent / "hoist_struct_ptr_args.py")
pass_ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pass_)

HEAD = ('target datalayout = "e-m:e-p:32:32-i64:64-n8:16:32-S128"\n'
        "%struct.A = type { ptr addrspace(1), i32 }\n\n"
        "define internal i32 @use(ptr addrspace(1) %p) #0 {\n"
        "entry:\n  ret i32 0\n}\n\n")


class Hoist(unittest.TestCase):
    def _run(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "mod.ll"
            path.write_text(text)
            argv = sys.argv
            sys.argv = ["hoist_struct_ptr_args.py", str(path)]
            note = io.StringIO()
            try:
                with contextlib.redirect_stdout(note):
                    pass_.main()
            finally:
                sys.argv = argv
            return path.read_text(), note.getvalue()

    def test_gep_member_load_becomes_a_trailing_argument(self):
        new, note = self._run(HEAD + (
            "define spir_kernel void @k(ptr addrspace(2) byval(%struct.A)"
            " align 8 %a, i32 %n) #0 {\n"
            "entry:\n"
            "  %g = getelementptr %struct.A, ptr addrspace(2) %a, i32 0, i32 0\n"
            "  %c = load ptr addrspace(1), ptr addrspace(2) %g, align 8\n"
            "  %r = call i32 @use(ptr addrspace(1) %c)\n"
            "  ret void\n}\n"))
        # the hoisted argument claims no alignment: the load's align describes
        # the slot, not the buffer, so nothing from it is evidence (w82)
        self.assertIn("ptr addrspace(1) noundef %m2vh0_of_a", new)
        self.assertNotIn("noundef align 8 %m2vh0_of_a", new)
        self.assertIn("call i32 @use(ptr addrspace(1) %m2vh0_of_a)", new)
        self.assertNotIn("%c = load", new)
        self.assertIn("hoisted 1 pointer member(s)", note)
        self.assertIn("retyped 1 struct(s)", note)

    def test_the_called_helper_keeps_its_signature(self):
        new, _ = self._run(HEAD + (
            "define internal i32 @use(ptr addrspace(2) byval(%struct.A)"
            " align 8 %a) #0 {\n"
            "entry:\n"
            "  %g = getelementptr %struct.A, ptr addrspace(2) %a, i32 0, i32 0\n"
            "  %c = load ptr addrspace(1), ptr addrspace(2) %g, align 8\n"
            "  ret i32 0\n}\n"
            "define spir_kernel void @k(i32 %n) #0 {\n"
            "entry:\n"
            "  %r = call i32 @use(null)\n"
            "  ret void\n}\n"))
        self.assertIn("define internal i32 @use(ptr addrspace(2) byval(%struct.A)"
                      " align 8 %a) #0 {", new)
        self.assertNotIn("m2vh", new)

    def test_a_dead_pointer_member_is_retyped_to_the_datalayout_width(self):
        new, _ = self._run(HEAD + (
            "define spir_kernel void @k(ptr addrspace(2) byval(%struct.A)"
            " align 8 %a, i32 %n) #0 {\n"
            "entry:\n"
            "  %g = getelementptr %struct.A, ptr addrspace(2) %a, i32 0, i32 0\n"
            "  %c = load ptr addrspace(1), ptr addrspace(2) %g, align 8\n"
            "  ret void\n}\n"))
        self.assertIn("%struct.A = type { i32, i32 }", new)

    def test_a_direct_member_load_without_a_gep_is_a_no_op(self):
        # analyse() learns the struct type from a gep on the argument; the
        # docstring's bare member-0 load without one is conservatively left
        # alone today. Pin the actual behavior so a change is deliberate.
        text = HEAD + (
            "define spir_kernel void @k(ptr addrspace(2) byval(%struct.A)"
            " align 8 %a, i32 %n) #0 {\n"
            "entry:\n"
            "  %c = load ptr addrspace(1), ptr addrspace(2) %a, align 8\n"
            "  ret void\n}\n")
        new, note = self._run(text)
        self.assertEqual(new, text)
        self.assertEqual(note, "")

    def test_an_uncalled_kernel_with_the_same_shape_hoists_too(self):
        new, note = self._run(HEAD + (
            "define spir_kernel void @k(ptr addrspace(2) byval(%struct.A)"
            " align 8 %a, i32 %n) #0 {\n"
            "entry:\n"
            "  %g = getelementptr %struct.A, ptr addrspace(2) %a, i32 0, i32 0\n"
            "  %c = load ptr addrspace(1), ptr addrspace(2) %g, align 8\n"
            "  ret void\n}\n"
            "define spir_kernel void @k2(ptr addrspace(2) byval(%struct.A)"
            " align 8 %a, i32 %n) #0 {\n"
            "entry:\n"
            "  %g2 = getelementptr %struct.A, ptr addrspace(2) %a, i32 0, i32 0\n"
            "  %c2 = load ptr addrspace(1), ptr addrspace(2) %g2, align 8\n"
            "  ret void\n}\n"))
        # the hoisted arguments claim no alignment (see the w82 note on the
        # single-hoist test): the slot's align is not the buffer's
        self.assertEqual(new.count("ptr addrspace(1) noundef %m2vh0_of_a"), 2)
        self.assertNotIn("align 8 %m2vh0_of_a", new)
        self.assertIn("hoisted 2 pointer member(s)", note)

    def test_the_hoisted_argument_claims_no_alignment_even_for_packed_align_1(self):
        # a packed-struct member load can carry align 1: both older spellings
        # (hardcoded 4, copied load align) would overstate the alignment the
        # provide - the miscompile direction. The argument inherits the
        # load's own alignment verbatim.
        module = (
            'target datalayout = "e-m:e-p:32:32-p1:64:64:64-i64:64-f80:128-n8:16:32"\n'
            '%struct.S = type { ptr addrspace(1), i32 }\n'
            "define spir_kernel void @k(ptr addrspace(1) noundef align 1 %a, i32 %n) #0 {\n"
            "  %g = getelementptr %struct.S, ptr addrspace(2) %a, i32 0, i32 0\n"
            "  %c = load ptr addrspace(1), ptr addrspace(2) %g, align 1\n"
            "  store ptr addrspace(1) %c, ptr addrspace(1) %out, align 4\n"
            "  ret void\n"
            "}\n"
        )
        new, _note = self._run(module)
        self.assertIn("ptr addrspace(1) noundef %m2vh0_of_a", new)
        self.assertNotIn("align 1 %m2vh0_of_a", new)
        self.assertNotIn("align 4 %m2vh0_of_a", new)


    def test_reused_ssa_names_do_not_hide_live_members_in_other_kernels(self):
        for names in (("%field", "%view", "%p"), ("%0", "%1", "%2")):
            with self.subTest(names=names):
                field, view, ptr = names

                def kernel(name, member):
                    return (
                        f"define spir_kernel void @{name}(ptr addrspace(1) %row) #0 {{\n"
                        "entry:\n"
                        f"  {field} = getelementptr %struct.{name}, ptr addrspace(1) %row, i32 0, i32 {member}\n"
                        f"  {view} = addrspacecast ptr addrspace(1) {field} to ptr addrspace(4)\n"
                        f"  {ptr} = load ptr addrspace(1), ptr addrspace(4) {view}, align 4\n"
                        f"  store i32 1, ptr addrspace(1) {ptr}, align 4\n"
                        "  ret void\n}\n"
                    )

                text = (
                    'target datalayout = "e-p:32:32"\n'
                    "%struct.First = type { ptr addrspace(1), ptr addrspace(1) }\n"
                    "%struct.Second = type { ptr addrspace(1), ptr addrspace(1) }\n\n"
                    + kernel("First", 0) + kernel("Second", 1)
                    + "attributes #0 = { nounwind }\n"
                )
                new, note = self._run(text)
                self.assertIn("%struct.First = type { ptr addrspace(1), i32 }", new)
                self.assertIn("%struct.Second = type { i32, ptr addrspace(1) }", new)
                self.assertEqual(new.count(f"{ptr} = load ptr addrspace(1)"), 2)
                self.assertIn("retyped 2 struct(s)", note)

    def test_casts_in_separate_functions_cannot_form_a_trace_cycle(self):
        text = (
            'target datalayout = "e-p:32:32"\n'
            "%struct.Row = type { ptr addrspace(1), ptr addrspace(1) }\n\n"
            "define spir_kernel void @k(ptr addrspace(1) %row) #0 {\n"
            "entry:\n"
            "  %field = getelementptr %struct.Row, ptr addrspace(1) %row, i32 0, i32 0\n"
            "  %view = addrspacecast ptr addrspace(1) %field to ptr addrspace(4)\n"
            "  %p = load ptr addrspace(1), ptr addrspace(4) %view, align 4\n"
            "  store i32 1, ptr addrspace(1) %p, align 4\n"
            "  ret void\n}\n"
            "define internal spir_func ptr addrspace(1) @as_device(ptr addrspace(4) %view) #0 {\n"
            "entry:\n"
            "  %field = addrspacecast ptr addrspace(4) %view to ptr addrspace(1)\n"
            "  ret ptr addrspace(1) %field\n}\n"
            "attributes #0 = { nounwind }\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "mod.ll"
            path.write_text(text)
            # Bound the subprocess: the old global map found an artificial
            # %field -> %view -> %field cycle instead of finishing.
            subprocess.run([sys.executable, spec.origin, str(path)], check=True, timeout=10)
            new = path.read_text()
        self.assertIn("%struct.Row = type { ptr addrspace(1), i32 }", new)
        self.assertIn("%field = addrspacecast ptr addrspace(4) %view to ptr addrspace(1)", new)

    def test_retype_honors_64bit_and_per_address_space_datalayouts(self):
        cases = (
            ("e-m:e-p:64:64-i64:64-n8:16:32", "i64", "i64"),
            ("e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-G1", "i64", "i64"),
            ("e-m:e-p:32:32-p1:64:64:64-i64:64-n8:16:32", "i64", "i32"),
            ("e-p:32:32-p1:64:64:64:32-p2:32:32-i64:64", "i64", "i32"),
        )
        for dl, as1_ty, as2_ty in cases:
            with self.subTest(datalayout=dl):
                text = (
                    f'target datalayout = "{dl}"\n'
                    "%struct.Mixed = type { ptr addrspace(1), ptr addrspace(2), i32 }\n\n"
                    "define spir_kernel void @k(ptr addrspace(2) byval(%struct.Mixed) %a) #0 {\n"
                    "entry:\n"
                    "  %g = getelementptr %struct.Mixed, ptr addrspace(2) %a, i32 0, i32 2\n"
                    "  %v = load i32, ptr addrspace(2) %g, align 4\n"
                    "  ret void\n}\n"
                )
                new, note = self._run(text)
                self.assertIn(f"%struct.Mixed = type {{ {as1_ty}, {as2_ty}, i32 }}", new)
                self.assertIn("retyped 1 struct(s)", note)

    def test_retype_refuses_when_integer_abi_alignment_differs_from_pointer(self):
        cases = (
            # Without i64:64, LLVM's default i64 ABI alignment is 32 bits, while p:64:64
            # has 64-bit ABI alignment; retyping would shift member 1 from byte 8 to 4.
            ("e-p:64:64", "%struct.Padded = type { i8, ptr addrspace(1), i32 }"),
            # p1 has 32-bit ABI alignment while i64 has 64-bit ABI alignment; retyping
            # would shift member 1 from byte 4 to 8.
            ("e-p:32:32-p1:64:32-i64:64", "%struct.Padded = type { i8, ptr addrspace(1), i32 }"),
        )
        for dl, expected_struct in cases:
            with self.subTest(datalayout=dl):
                text = (
                    f'target datalayout = "{dl}"\n'
                    "%struct.Padded = type { i8, ptr addrspace(1), i32 }\n\n"
                    "define spir_kernel void @k(ptr addrspace(2) byval(%struct.Padded) %a) #0 {\n"
                    "entry:\n"
                    "  %g = getelementptr %struct.Padded, ptr addrspace(2) %a, i32 0, i32 2\n"
                    "  %v = load i32, ptr addrspace(2) %g, align 4\n"
                    "  ret void\n}\n"
                )
                new, note = self._run(text)
                self.assertIn(expected_struct, new)
                self.assertEqual(note, "")

    def test_retype_refuses_missing_or_ambiguous_datalayout(self):
        body = (
            "%struct.S = type { ptr addrspace(1), i32 }\n\n"
            "define spir_kernel void @k(ptr addrspace(2) byval(%struct.S) %a) #0 {\n"
            "entry:\n"
            "  %g = getelementptr %struct.S, ptr addrspace(2) %a, i32 0, i32 1\n"
            "  %v = load i32, ptr addrspace(2) %g, align 4\n"
            "  ret void\n}\n"
        )
        headers = (
            "",
            'target datalayout = "e-p:32:32"\ntarget datalayout = "e-p:64:64-i64:64"\n',
            'target datalayout = "e-p:32:32-p1:64:64-p1:32:32-i64:64"\n',
            'target datalayout = "e-p:32:32-p0:64:64-i64:64"\n',
        )
        for header in headers:
            with self.subTest(header=header):
                new, note = self._run(header + body)
                self.assertIn("%struct.S = type { ptr addrspace(1), i32 }", new)
                self.assertEqual(note, "")


if __name__ == "__main__":
    unittest.main()
