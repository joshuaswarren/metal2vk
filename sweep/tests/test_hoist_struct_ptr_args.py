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
        self.assertIn("ptr addrspace(1) noundef align 4 %m2vh0_of_a", new)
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
        self.assertEqual(new.count("ptr addrspace(1) noundef align 4 %m2vh0_of_a"), 2)
        self.assertIn("hoisted 2 pointer member(s)", note)

    def test_a_reused_gep_name_does_not_hide_a_live_member(self):
        head = HEAD.replace("{ ptr addrspace(1), i32 }",
                            "{ ptr addrspace(1), ptr addrspace(1), i32 }")
        helper = (
            "define internal ptr addrspace(1) @read_a(ptr addrspace(2) %a) #0 {\n"
            "entry:\n"
            "  %g = getelementptr %struct.A, ptr addrspace(2) %a, i32 0, i32 0\n"
            "  %field = load ptr addrspace(1), ptr addrspace(2) %g, align 4\n"
            "  ret ptr addrspace(1) %field\n}\n"
        )
        kernel = (
            "define spir_kernel void @k(ptr addrspace(2) %a) #0 {\n"
            "entry:\n"
            "  %g = alloca i32, align 4\n"
            "  %v = call ptr addrspace(1) @read_a(ptr addrspace(2) %a)\n"
            "  ret void\n}\n"
        )
        for first, second in ((helper, kernel), (kernel, helper)):
            with self.subTest(helper_first=first == helper):
                new, note = self._run(head + first + second)
                # Field 0 is still read by the called helper. Field 1 really
                # is dead and can still become an integer.
                self.assertIn("%struct.A = type { ptr addrspace(1), i32, i32 }", new)
                self.assertIn(helper, new)
                self.assertIn("hoisted 0 pointer member(s), retyped 1 struct(s)", note)

    def test_same_name_in_another_signature_does_not_make_a_local_an_argument(self):
        text = HEAD + (
            "define internal i32 @local(ptr addrspace(2) %base) #0 {\n"
            "entry:\n"
            "  %a = getelementptr i8, ptr addrspace(2) %base, i32 0\n"
            "  %g = getelementptr %struct.A, ptr addrspace(2) %a, i32 0, i32 1\n"
            "  %value = load i32, ptr addrspace(2) %g, align 4\n"
            "  ret i32 %value\n}\n"
            "define spir_kernel void @k(i32 %a) #0 {\n"
            "entry:\n"
            "  ret void\n}\n"
        )
        self.assertEqual(self._run(text), (text, ""))

    def test_other_functions_cannot_resolve_an_unknown_pointer_origin(self):
        text = HEAD + (
            "define internal ptr addrspace(1) @pick(i1 %which, ptr addrspace(2) %x, ptr addrspace(2) %y) #0 {\n"
            "entry:\n"
            "  %src = select i1 %which, ptr addrspace(2) %x, ptr addrspace(2) %y\n"
            "  %value = load ptr addrspace(1), ptr addrspace(2) %src, align 4\n"
            "  ret ptr addrspace(1) %value\n}\n"
            "define spir_kernel void @k(ptr addrspace(2) %a) #0 {\n"
            "entry:\n"
            "  %src = alloca i32, align 4\n"
            "  %g = getelementptr %struct.A, ptr addrspace(2) %a, i32 0, i32 1\n"
            "  %n = load i32, ptr addrspace(2) %g, align 4\n"
            "  ret void\n}\n"
        )
        self.assertEqual(self._run(text), (text, ""))


if __name__ == "__main__":
    unittest.main()
