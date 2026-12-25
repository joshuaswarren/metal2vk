"""hoist_struct_ptr_args end-to-end on minimal modules: a gep+load of a
pointer member becomes a trailing kernel argument, the struct's dead pointer
member is retyped to the datalayout width, called functions and unhandled
shapes are left alone. Pure text; no compiler, no GPU."""

import contextlib
import importlib.util
import io
import pathlib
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
        # the hoisted argument claims the alignment the load used (align 8
        # here), not a hardcoded 4
        self.assertIn("ptr addrspace(1) noundef align 8 %m2vh0_of_a", new)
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
        # the hoisted argument claims the load's own alignment (align 8 here),
        # not a hardcoded 4 - same rule test_the_claimed_align_is_the_loads_own
        # pins for the packed case
        self.assertEqual(new.count("ptr addrspace(1) noundef align 8 %m2vh0_of_a"), 2)
        self.assertIn("hoisted 2 pointer member(s)", note)

    def test_the_claimed_align_is_the_loads_own_not_a_hardcoded_four(self):
        # a packed-struct member load can carry align 1: claiming 4 for the
        # hoisted argument would overstate the alignment the caller must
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
        self.assertIn("ptr addrspace(1) noundef align 1 %m2vh0_of_a", new)


if __name__ == "__main__":
    unittest.main()
