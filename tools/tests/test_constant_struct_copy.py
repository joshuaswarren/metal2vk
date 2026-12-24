#!/usr/bin/env python3
"""cases/constant_struct_copy.metal: a struct copied out of `constant` memory, as a by-value argument, as a local, and
inside a template. Checked three ways:

  Diagnostics  sweep/constant_copy.py on clang output written here: which expressions it wraps and which it leaves. No
               compiler.
  Shim         the kernel compiled for this machine through constant_copy.compile() and run one thread per row. Every
               word it writes must equal the reference: the test values are whole numbers and powers of two, so the
               reference is exact however the compiler contracts a multiply and an add. Without the wrapping the
               kernel does not compile, which is the negative control. Needs CLANG and a C++ compiler.
  FrontDoor    the sweep driver on the case: the copies it wraps, and a module spirv-val accepts. Needs CLANG, OPT,
               CLSPV and SPIRV_VAL.

None of this is a GPU run. A missing tool skips its layer, or fails it when M2V_REQUIRE_E2E is set.
"""
import json
import os
import pathlib
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CASE = ROOT / "cases" / "constant_struct_copy.metal"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "sweep"))
import constant_copy
import test_coopmat_epilogue as harness

NOTE = ("{file}:69:8: note: candidate constructor (the implicit copy constructor) not viable: cannot bind reference in address space "
        "'__constant' to object in address space '__generic' in 1st argument")
MOVE = NOTE.replace("copy constructor", "move constructor")


def diagnostic(ranges, line=3, col=1, file="k.cl", kind="const __private Seg", notes=(NOTE, MOVE)):
    """One error as clang prints it with -fdiagnostics-print-source-range-info, and its notes."""
    spans = "".join("{{{}:{}-{}:{}}}".format(*r) for r in ranges)
    head = f"{file}:{line}:{col}:{spans}: error: no matching constructor for initialization of '{kind}'"
    return "\n".join([head, "    3 |   source line", "      |   ^~~~", *(n.replace("{file}", file) for n in notes)]) + "\n"


TEXT = """struct Seg { uint a; };
float use(Seg s);
float f(constant Seg* segs, constant Seg& one, uint i) {
  const Seg seg = segs[i];
  return use(one) + use(segs[i + 1]) + (float)seg.a;
}
"""


class Diagnostics(unittest.TestCase):
    def test_an_initializer_is_wrapped(self):
        # the caret is at the variable, the range is the initializer
        out = constant_copy.rewrite(TEXT, diagnostic([(4, 19, 4, 26)], line=4, col=13), "k.cl")
        self.assertEqual(out, TEXT.replace("= segs[i];", "= m2v_constant_value(segs[i]);"))

    def test_an_argument_is_wrapped(self):
        out = constant_copy.rewrite(TEXT, diagnostic([(5, 14, 5, 17)], line=5, col=14), "k.cl")
        self.assertEqual(out, TEXT.replace("use(one)", "use(m2v_constant_value(one))"))

    def test_copies_on_one_line_are_all_wrapped(self):
        # the second range is in the columns of the text before the first was wrapped
        both = diagnostic([(5, 14, 5, 17)], line=5) + diagnostic([(5, 25, 5, 36)], line=5)
        out = constant_copy.rewrite(TEXT, both, "k.cl")
        self.assertIn("return use(m2v_constant_value(one)) + use(m2v_constant_value(segs[i + 1])) + (float)seg.a;", out)
        self.assertEqual(constant_copy.rewrite(TEXT, diagnostic([(5, 25, 5, 36)], line=5) + diagnostic([(5, 14, 5, 17)], line=5), "k.cl"), out)

    def test_a_template_reports_one_copy_once_per_instance(self):
        twice = diagnostic([(4, 19, 4, 26)], line=4) * 2
        self.assertEqual(constant_copy.failed_copies(twice, "k.cl"), [(4, 19, 4, 26)])
        self.assertEqual(constant_copy.rewrite(TEXT, twice, "k.cl").count("m2v_constant_value("), 1)

    def test_an_expression_over_two_lines(self):
        text = "float f(constant Seg* segs, uint i) {\n  return use(segs[\n      i + 1]);\n}\n"
        out = constant_copy.rewrite(text, diagnostic([(2, 14, 3, 13)], line=2), "k.cl")
        self.assertEqual(out, "float f(constant Seg* segs, uint i) {\n  return use(m2v_constant_value(segs[\n      i + 1]));\n}\n")

    def test_the_notes_that_follow_an_instantiation_note_count(self):
        inst = "k.cl:9:3: note: in instantiation of function template specialization 'g<1U>' requested here"
        self.assertEqual(constant_copy.failed_copies(diagnostic([(4, 19, 4, 26)], line=4, notes=(inst, NOTE)), "k.cl"), [(4, 19, 4, 26)])

    def test_a_constructor_that_fails_for_another_reason_is_left(self):
        other = "{file}:1:8: note: candidate constructor (the implicit copy constructor) not viable: no known conversion from 'int' to 'const Seg'"
        private = NOTE.replace("'__constant'", "'__private'")
        for notes in ((), (other,), (private,)):
            with self.subTest(notes=notes):
                self.assertIsNone(constant_copy.rewrite(TEXT, diagnostic([(4, 19, 4, 26)], line=4, notes=notes), "k.cl"))

    def test_a_note_belongs_to_the_error_above_it(self):
        # the first error has no such note; the note after the second error does not reach back to it
        first = diagnostic([(5, 14, 5, 17)], line=5, notes=())
        second = diagnostic([(4, 19, 4, 26)], line=4)
        self.assertEqual(constant_copy.failed_copies(first + second, "k.cl"), [(4, 19, 4, 26)])
        self.assertEqual(constant_copy.failed_copies(second + first, "k.cl"), [(4, 19, 4, 26)])

    def test_another_error_is_not_read(self):
        text = diagnostic([(4, 19, 4, 26)], line=4).replace("no matching constructor for initialization of", "no viable conversion from")
        self.assertEqual(constant_copy.failed_copies(text, "k.cl"), [])

    def test_a_location_outside_the_text_is_left(self):
        # a header of the shim, and the driver's wrapper after its #line
        for file in ("/repo/include/metal_stdlib", "m2v-wrapper", "other/k.cl"):
            with self.subTest(file=file):
                self.assertIsNone(constant_copy.rewrite(TEXT, diagnostic([(4, 19, 4, 26)], line=4, file=file), "k.cl"))
        self.assertIsNotNone(constant_copy.rewrite(TEXT, diagnostic([(4, 19, 4, 26)], line=4, file="/tmp/x/k.cl"), pathlib.Path("/tmp/x/k.cl")))

    def test_an_error_without_one_range_is_left(self):
        self.assertIsNone(constant_copy.rewrite(TEXT, diagnostic([], line=4), "k.cl"))
        self.assertIsNone(constant_copy.rewrite(TEXT, diagnostic([(4, 19, 4, 26), (5, 14, 5, 17)], line=4), "k.cl"))

    def test_a_range_that_is_not_one_expression_is_left(self):
        cases = {
            "past the last line": (9, 1, 9, 4),
            "the line after the last": (len(TEXT.split("\n")) + 1, 1, len(TEXT.split("\n")) + 1, 4),
            "past the end of the line": (4, 19, 4, 40),
            "an opening bracket that never closes": (5, 10, 5, 17),   # use(one
            "empty": (4, 19, 4, 19),
            "backwards": (4, 26, 4, 19),
            "a bracket that closes outside": (4, 19, 4, 24),       # segs[
            "a bracket that opened outside": (4, 24, 4, 26),       # i]
            "a statement end": (4, 19, 4, 27),                     # segs[i];
            "leading blank": (4, 18, 4, 26),
            "column 0": (4, 0, 4, 5),
        }
        for name, rng in cases.items():
            with self.subTest(name):
                self.assertIsNone(constant_copy.rewrite(TEXT, diagnostic([rng], line=rng[0]), "k.cl"))

    def test_a_range_that_runs_past_its_line_is_left(self):
        # the columns past the end of line 1 would land in `two`, and `one\n+tw` looks like an operand
        text = "Seg s = one\n+two;\n"
        self.assertEqual(text[8:15], "one\n+tw")
        self.assertIsNone(constant_copy.rewrite(text, diagnostic([(1, 9, 1, 16)], line=1), "k.cl"))
        # one past the last character is the end of the line, which a range may name
        self.assertEqual(constant_copy.rewrite(text, diagnostic([(1, 9, 1, 12)], line=1), "k.cl"), "Seg s = m2v_constant_value(one)\n+two;\n")

    def test_a_column_counts_bytes(self):
        # clang's column for `segs[i]` after a comment of 7 characters and 10 bytes
        text = "/* caf\u00e9 \u2014 */ const Seg s = segs[i];\n"
        col = len(text.split("segs")[0].encode()) + 1
        self.assertEqual(col, text.index("segs") + 1 + 3)
        self.assertEqual(constant_copy.rewrite(text, diagnostic([(1, col, 1, col + 7)], line=1), "k.cl"), text.replace("segs[i]", "m2v_constant_value(segs[i])"))
        # a column inside a character names nothing
        inside = len(b"/* caf") + 2
        self.assertIsNone(constant_copy.rewrite(text, diagnostic([(1, inside, 1, col + 7)], line=1), "k.cl"))
        # and the end of the line is counted in bytes too
        self.assertIsNone(constant_copy.rewrite(text, diagnostic([(1, col, 1, len(text.encode()) + 5)], line=1), "k.cl"))

    def test_two_statements_are_not_one_operand(self):
        text = "Seg s = a; Seg t = b;\n"
        self.assertEqual(text[8:20], "a; Seg t = b")
        self.assertIsNone(constant_copy.rewrite(text, diagnostic([(1, 9, 1, 21)], line=1), "k.cl"))

    def test_brackets_pair_by_kind(self):
        text = "Seg s = pick(segs[i)];\n"
        self.assertEqual(text[8:21], "pick(segs[i)]")       # as many closing brackets as opening ones, in the wrong order
        self.assertIsNone(constant_copy.rewrite(text, diagnostic([(1, 9, 1, 22)], line=1), "k.cl"))

    def test_a_preprocessor_line_is_left(self):
        text = "#define FIRST(segs) use(segs[0])\nfloat f(constant Seg* segs) { return FIRST(segs); }\n"
        self.assertIsNone(constant_copy.rewrite(text, diagnostic([(1, 25, 1, 32)], line=1), "k.cl"))
        # an expression that runs over one
        text = "float f(constant Seg* segs) {\n  return use(segs[\n#if 1\n 0]);\n#endif\n}\n"
        self.assertIsNone(constant_copy.rewrite(text, diagnostic([(2, 14, 4, 4)], line=2), "k.cl"))

    def test_a_wrapped_copy_is_not_wrapped_again(self):
        once = constant_copy.rewrite(TEXT, diagnostic([(4, 19, 4, 26)], line=4), "k.cl")
        # clang would name the same expression again if the helper did not compile
        self.assertIsNone(constant_copy.rewrite(once, diagnostic([(4, 38, 4, 45)], line=4), "k.cl"))

    def test_of_two_ranges_that_overlap_the_first_is_wrapped(self):
        both = diagnostic([(5, 21, 5, 37)], line=5) + diagnostic([(5, 25, 5, 36)], line=5)   # use(segs[i + 1]) and its argument
        self.assertEqual(constant_copy.rewrite(TEXT, both, "k.cl").count("m2v_constant_value("), 1)
        self.assertIn("m2v_constant_value(use(segs[i + 1]))", constant_copy.rewrite(TEXT, both, "k.cl"))

    def test_an_assignment_is_wrapped_on_its_right_side(self):
        text = "void f(constant Seg* segs) {\n  Seg s;\n  s = segs[0];\n}\n"
        head = "k.cl:3:5:{3:3-3:4}{3:7-3:14}: error: no viable overloaded '='"
        note = "k.cl:1:8:{1:8-1:11}: note: candidate function (the implicit copy assignment operator) not viable: " + constant_copy.MARK + " to object"
        self.assertEqual(constant_copy.rewrite(text, head + "\n" + note + "\n", "k.cl"), text.replace("= segs[0]", "= m2v_constant_value(segs[0])"))
        # the note of a constructor does not make an assignment one, nor the other way round
        self.assertIsNone(constant_copy.rewrite(text, head + "\n" + NOTE.replace("{file}", "k.cl") + "\n", "k.cl"))
        self.assertIsNone(constant_copy.rewrite(TEXT, diagnostic([(4, 19, 4, 26)], line=4, notes=(note,)), "k.cl"))
        # an assignment has two ranges, a constructor one
        self.assertIsNone(constant_copy.rewrite(text, head.replace("{3:3-3:4}", "") + "\n" + note + "\n", "k.cl"))

    def test_a_braced_initializer_is_wrapped_inside_the_braces(self):
        text = "void f(constant Seg* segs) {\n  Seg s{segs[0]};\n  Seg t{segs[0], 1};\n  Seg u{};\n}\n"
        self.assertEqual(constant_copy.rewrite(text, diagnostic([(2, 8, 2, 17)], line=2), "k.cl"), text.replace("s{segs[0]}", "s{m2v_constant_value(segs[0])}"))
        self.assertIsNone(constant_copy.rewrite(text, diagnostic([(3, 8, 3, 20)], line=3), "k.cl"))     # a list of two
        self.assertIsNone(constant_copy.rewrite(text, diagnostic([(4, 8, 4, 10)], line=4), "k.cl"))     # an empty list

    def test_a_lambda_that_captures_the_object_is_left(self):
        # the range is the capture, and the member it initializes is in `constant` memory: nothing here is an operand
        text = "float f(constant Seg& one) {\n  auto g = [=]() { return one.a; };\n  auto h = [one]() { return one.a; };\n  return g() + h();\n}\n"
        self.assertIsNone(constant_copy.rewrite(text, diagnostic([(2, 13, 2, 14)], line=2, kind="__constant Seg"), "k.cl"))
        self.assertIsNone(constant_copy.rewrite(text, diagnostic([(3, 13, 3, 16)], line=3, kind="__constant Seg"), "k.cl"))
        # `=` is not an operand whatever is being initialized
        self.assertIsNone(constant_copy.rewrite(text, diagnostic([(2, 13, 2, 14)], line=2), "k.cl"))

    def test_text_that_does_not_start_or_end_like_an_operand_is_left(self):
        text = "Seg s = pick(a) + b, c;\n"
        for name, rng in {"ends in an operator": (1, 9, 1, 18), "starts with an operator": (1, 17, 1, 20), "ends in a comma": (1, 19, 1, 21)}.items():
            with self.subTest(name):
                self.assertIsNone(constant_copy.rewrite(text, diagnostic([rng], line=1), "k.cl"))
        # a parenthesized one, a dereference and a qualified name are operands
        for text, rng, want in (("Seg s = (a);\n", (1, 9, 1, 12), "Seg s = m2v_constant_value((a));\n"),
                                ("Seg s = *p;\n", (1, 9, 1, 11), "Seg s = m2v_constant_value(*p);\n"),
                                ("Seg s = ::one;\n", (1, 9, 1, 14), "Seg s = m2v_constant_value(::one);\n")):
            with self.subTest(text):
                self.assertEqual(constant_copy.rewrite(text, diagnostic([rng], line=1), "k.cl"), want)

    def test_nothing_to_wrap(self):
        self.assertIsNone(constant_copy.rewrite(TEXT, "", "k.cl"))
        self.assertIsNone(constant_copy.rewrite(TEXT, "k.cl:4:3: error: use of undeclared identifier 'x'\n", "k.cl"))


PICK = """struct Mark { int a; };
Mark zero();
int f(device const Mark* marks, constant Mark* fixed, uint i, uint n) {
  const Mark local = {1};
  const Mark a = i < n ? marks[i] : zero();
  const Mark b = i < n ? marks[i + 1] : local;
  const Mark c = i < n ? zero() : fixed[i];
  return a.a + b.a + c.a;
}
"""


def at(text, line, piece):
    """The range clang gives `piece` on a line of `text`: 1-based, the end one past the last character."""
    col = text.split("\n")[line - 1].index(piece) + 1
    return (line, col, line, col + len(piece))


def conditional(text, line, second, third, types, file="k.cl"):
    """The error of a conditional on a line of `text`, as clang prints it with -fdiagnostics-print-source-range-info: the caret at the `?`,
    the ranges of the two operands it picks from."""
    spans = "".join("{{{}:{}-{}:{}}}".format(*r) for r in (at(text, line, second), at(text, line, third)))
    col = text.split("\n")[line - 1].index("?") + 1
    return f"{file}:{line}:{col}:{spans}: error: incompatible operand types ({types})\n    {line} |   source line\n      |   ^ ~~~~   ~~~~\n"


class Operands(unittest.TestCase):
    """A conditional between two operands of one class that clang gives no common type: the objects are wrapped, a value is not."""

    def test_the_object_is_wrapped_and_the_value_is_not(self):
        out = constant_copy.rewrite(PICK, conditional(PICK, 5, "marks[i]", "zero()", "'const __global Mark' and 'Mark'"), "k.cl")
        self.assertEqual(out, PICK.replace("? marks[i] : zero()", "? m2v_constant_value(marks[i]) : zero()"))
        out = constant_copy.rewrite(PICK, conditional(PICK, 7, "zero()", "fixed[i]", "'Mark' and 'const __constant Mark'"), "k.cl")
        self.assertEqual(out, PICK.replace("? zero() : fixed[i]", "? zero() : m2v_constant_value(fixed[i])"))

    def test_two_objects_are_both_wrapped(self):
        for types in ("'const __global Mark' and 'const __private Mark'", "'__global Mark' and '__private Mark'", "'const __global Mark' and 'const Mark'"):
            with self.subTest(types):
                out = constant_copy.rewrite(PICK, conditional(PICK, 6, "marks[i + 1]", "local", types), "k.cl")
                self.assertEqual(out, PICK.replace("? marks[i + 1] : local", "? m2v_constant_value(marks[i + 1]) : m2v_constant_value(local)"))
        self.assertEqual(constant_copy.failed_copies(conditional(PICK, 6, "marks[i + 1]", "local", "'__global Mark' and '__private Mark'"), "k.cl"),
                         [at(PICK, 6, "marks[i + 1]"), at(PICK, 6, "local")])

    def test_an_alias_is_read_as_the_class_it_names(self):
        aka = "'const __global Tag' (aka 'const __global Mark') and 'Mark'"
        self.assertIn("? m2v_constant_value(marks[i]) : zero()", constant_copy.rewrite(PICK, conditional(PICK, 5, "marks[i]", "zero()", aka), "k.cl"))
        both = "'const __global Tag' (aka 'const __global Mark') and 'const __private Other' (aka 'const __private Mark')"
        self.assertEqual(constant_copy.rewrite(PICK, conditional(PICK, 6, "marks[i + 1]", "local", both), "k.cl").count("m2v_constant_value("), 2)
        # two names of two classes
        other = "'const __global Tag' (aka 'const __global Mark') and 'Seg'"
        self.assertIsNone(constant_copy.rewrite(PICK, conditional(PICK, 5, "marks[i]", "zero()", other), "k.cl"))

    def test_operands_that_no_copy_gives_a_common_type_are_left(self):
        left = {
            "two classes": "'__global Mark' and '__private Seg'",
            "a class and a number": "'const __global Mark' and 'int'",
            "two numbers": "'float4' and 'int'",
            "pointers into two address spaces": "'__global float *' and '__private float *'",
            "pointers to one class": "'const __global Mark *' and 'const __private Mark *'",
            "references": "'__global Mark &' and '__private Mark &'",
            "arrays": "'const __global Mark[2]' and 'const __private Mark[2]'",
            "functions": "'Mark (*)(int) __global' and 'Mark (*)(int)'",
            "no address space": "'const Mark' and 'Mark'",
            "one class in one address space": "'__global Mark' and '__global Mark'",
        }
        for name, types in left.items():
            with self.subTest(name):
                self.assertIsNone(constant_copy.rewrite(PICK, conditional(PICK, 5, "marks[i]", "zero()", types), "k.cl"))

    def test_another_message_is_not_read(self):
        text = conditional(PICK, 5, "marks[i]", "zero()", "'const __global Mark' and 'Mark'")
        for other in ("invalid operands to binary expression ('const __global Mark' and 'Mark')",
                      "incompatible operand types ('const __global Mark' and 'Mark') in a note that goes on"):
            with self.subTest(other):
                self.assertEqual(constant_copy.failed_copies(text.replace("incompatible operand types ('const __global Mark' and 'Mark')", other), "k.cl"), [])

    def test_a_conditional_that_a_macro_writes_is_left(self):
        # `PICK(c, marks[i], local)`: clang gives the macro's call as the range of both operands, and wrapping the call changes nothing
        text = PICK.replace("i < n ? marks[i] : zero()", "PICK(i < n, marks[i], zero())")
        call = at(text, 5, "PICK(i < n, marks[i], zero())")
        spans = "{{{}:{}-{}:{}}}".format(*call) * 2
        self.assertIsNone(constant_copy.rewrite(text, f"k.cl:5:18:{spans}: error: incompatible operand types ('const __global Mark' and 'Mark')\n", "k.cl"))
        # and two ranges that overlap are not two operands
        inner = at(text, 5, "marks[i]")
        spans = "{{{}:{}-{}:{}}}".format(*call) + "{{{}:{}-{}:{}}}".format(*inner)
        self.assertIsNone(constant_copy.rewrite(text, f"k.cl:5:18:{spans}: error: incompatible operand types ('const __global Mark' and 'const __private Mark')\n", "k.cl"))

    def test_an_error_without_two_ranges_is_left(self):
        text = conditional(PICK, 5, "marks[i]", "zero()", "'const __global Mark' and 'Mark'")
        one = re.sub(r"\{\d+:\d+-\d+:\d+\}:", ":", text)
        self.assertEqual(one.count("{"), 1)
        self.assertIsNone(constant_copy.rewrite(PICK, one, "k.cl"))
        self.assertIsNone(constant_copy.rewrite(PICK, unranged(text), "k.cl"))
        three = text.replace(": error:", "{5:3-5:8}: error:")
        self.assertIsNone(constant_copy.rewrite(PICK, three, "k.cl"))

    def test_a_location_outside_the_text_is_left(self):
        self.assertIsNone(constant_copy.rewrite(PICK, conditional(PICK, 5, "marks[i]", "zero()", "'const __global Mark' and 'Mark'", file="/repo/include/m2v_extra.h"), "k.cl"))

    def test_an_operand_that_is_not_one_expression_is_left_and_the_other_is_wrapped(self):
        # text that does not end like an operand is not wrapped; the compile after it then has the error it had
        text = PICK.replace("marks[i + 1] : local", "marks[i + 1] + : local")
        out = constant_copy.rewrite(text, conditional(text, 6, "marks[i + 1] +", "local", "'__global Mark' and '__private Mark'"), "k.cl")
        self.assertEqual(out, text.replace(": local", ": m2v_constant_value(local)"))

    def test_a_conditional_and_a_copy_in_one_compile(self):
        seg = "struct Seg { uint a; };\nfloat use(Seg s);\nfloat f(constant Seg* segs, device Seg* dev, constant Seg& one, uint i) {\n" \
              "  const Seg s = i ? dev[i] : Seg{1u};\n  return use(one) + (float)s.a;\n}\n"
        both = conditional(seg, 4, "dev[i]", "Seg{1u}", "'__global Seg' and 'Seg'") + diagnostic([at(seg, 5, "one")], line=5)
        out = constant_copy.rewrite(seg, both, "k.cl")
        self.assertIn("i ? m2v_constant_value(dev[i]) : Seg{1u};", out)
        self.assertIn("use(m2v_constant_value(one))", out)

    def test_compile_asks_for_the_ranges_of_a_conditional(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        path = pathlib.Path(d.name) / "k.cl"
        path.write_text(PICK)
        ranged = conditional(PICK, 6, "marks[i + 1]", "local", "'__global Mark' and '__private Mark'", file=str(path))
        cc = Compiler(path, [(1, unranged(ranged)), (1, ranged), (0, "with the flag"), (0, "plain")])
        self.assertEqual(constant_copy.compile(path, cc), (0, "plain", 2))
        self.assertEqual([c[0] for c in cc.calls], [(), (constant_copy.FLAG,), (constant_copy.FLAG,), ()])
        self.assertIn("? m2v_constant_value(marks[i + 1]) : m2v_constant_value(local);", path.read_text())

    def test_a_round_that_brings_an_error_to_a_wrapped_conditional_is_undone(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        path = pathlib.Path(d.name) / "k.cl"
        path.write_text(PICK)
        ranged = conditional(PICK, 6, "marks[i + 1]", "local", "'__global Mark' and '__private Mark'", file=str(path))
        new = f"{path}:6:30: error: no matching function for call to 'm2v_constant_value'\n"
        cc = Compiler(path, [(1, unranged(ranged)), (1, ranged), (1, new)])
        self.assertEqual(constant_copy.compile(path, cc), (1, unranged(ranged), 0))
        self.assertEqual(path.read_text(), PICK)
        self.assertEqual(cc.answers, [])


class Compiler:
    """Stands in for clang: each call answers with the next (exit status, output) and records the flags and the text it saw."""

    def __init__(self, path, answers):
        self.path, self.answers, self.calls = path, list(answers), []

    def __call__(self, flags):
        self.calls.append((tuple(flags), self.path.read_text()))
        return self.answers.pop(0)


def unranged(text):
    """A diagnostic of this file without its ranges."""
    return re.sub(r":(?:\{\d+:\d+-\d+:\d+\})+: ", ": ", text)


class Rounds(unittest.TestCase):
    """compile() against a compiler that answers from a list: the plain command first, the command with the flag while it wraps, the plain
    command again at the end."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = pathlib.Path(d.name) / "k.cl"
        self.path.write_text(TEXT)
        self.first = diagnostic([(4, 19, 4, 26)], line=4, file=str(self.path))
        self.second = diagnostic([(5, 14, 5, 17)], line=5, file=str(self.path))
        self.wrapped_once = TEXT.replace("= segs[i];", "= m2v_constant_value(segs[i]);")

    def error(self, line, message, notes=()):
        return "\n".join([f"{self.path}:{line}:3: error: {message}", *notes]) + "\n"

    def test_a_compile_that_succeeds_is_run_once(self):
        cc = Compiler(self.path, [(0, "")])
        self.assertEqual(constant_copy.compile(self.path, cc), (0, "", 0))
        self.assertEqual([c[0] for c in cc.calls], [()])
        self.assertEqual(self.path.read_text(), TEXT)

    def test_another_error_is_returned_as_it_is(self):
        cc = Compiler(self.path, [(1, "k.cl:1:1: error: unknown type name 'Seg'\n")])
        self.assertEqual(constant_copy.compile(self.path, cc), (1, "k.cl:1:1: error: unknown type name 'Seg'\n", 0))
        self.assertEqual(len(cc.calls), 1)

    def test_a_warning_that_names_the_address_space_changes_nothing(self):
        # the mark is in the output, but the compile succeeded
        cc = Compiler(self.path, [(0, self.first)])
        self.assertEqual(constant_copy.compile(self.path, cc), (0, self.first, 0))
        self.assertEqual(len(cc.calls), 1)

    def test_one_round(self):
        cc = Compiler(self.path, [(1, unranged(self.first)), (1, self.first), (0, "with the flag"), (0, "plain")])
        self.assertEqual(constant_copy.compile(self.path, cc), (0, "plain", 1))
        # the ranges are asked for only after the plain command failed with the mark, and the result is the plain command's again
        self.assertEqual([c[0] for c in cc.calls], [(), (constant_copy.FLAG,), (constant_copy.FLAG,), ()])
        self.assertEqual([c[1] for c in cc.calls], [TEXT, TEXT, self.wrapped_once, self.wrapped_once])
        self.assertEqual(self.path.read_text(), self.wrapped_once)

    def test_a_copy_that_shows_in_the_second_round(self):
        # the second diagnostic is in the columns of the text as the first round left it
        cc = Compiler(self.path, [(1, self.first), (1, self.first), (1, self.second), (0, ""), (0, "")])
        self.assertEqual(constant_copy.compile(self.path, cc), (0, "", 2))
        self.assertEqual(self.path.read_text().count("m2v_constant_value("), 2)
        self.assertEqual(len(cc.calls), 5)

    def test_a_round_that_compiles_is_the_last(self):
        # whatever the output of the successful run says
        cc = Compiler(self.path, [(1, self.first), (1, self.first), (0, self.second), (0, "")])
        self.assertEqual(constant_copy.compile(self.path, cc), (0, "", 1))
        self.assertEqual(self.path.read_text(), self.wrapped_once)

    def test_the_error_that_remains_is_returned(self):
        # an error on another line, which the failed copy had hidden
        left = self.error(2, "no matching function for call to 'use'")
        cc = Compiler(self.path, [(1, self.first), (1, self.first), (1, "with the flag: " + left), (1, left)])
        self.assertEqual(constant_copy.compile(self.path, cc), (1, left, 1))
        self.assertEqual(self.path.read_text(), self.wrapped_once)

    def test_a_copy_it_cannot_wrap_ends_the_rounds(self):
        plain = unranged(self.first)
        cc = Compiler(self.path, [(1, plain), (1, plain)])
        self.assertEqual(constant_copy.compile(self.path, cc), (1, plain, 0))
        self.assertEqual(self.path.read_text(), TEXT)
        self.assertEqual(len(cc.calls), 2)

    def test_the_rounds_end(self):
        # a compiler that names a new copy every time, from the right so that the columns to its left hold
        calls = constant_copy.ROUNDS + 2
        self.path.write_text("\n\n\n" + "use(a); " * calls + "\n")
        answers = [(1, diagnostic([(4, 5 + 8 * n, 4, 6 + 8 * n)], line=4, file=str(self.path))) for n in reversed(range(calls))]
        cc = Compiler(self.path, [answers[0], *answers[:constant_copy.ROUNDS + 1], (1, "plain")])
        self.assertEqual(constant_copy.compile(self.path, cc), (1, "plain", constant_copy.ROUNDS))
        self.assertEqual(cc.answers, [])
        self.assertEqual(self.path.read_text().count("m2v_constant_value("), constant_copy.ROUNDS)

    def undone(self, after):
        """True when compile() undoes its first round after the compiler answers it with `after`."""
        plain = unranged(self.first)
        cc = Compiler(self.path, [(1, plain), (1, self.first), (1, after), (0, ""), (0, "")])    # the last two for a round that is kept
        got = constant_copy.compile(self.path, cc)
        return got == (1, plain, 0) and self.path.read_text() == TEXT and len(cc.calls) == 3

    def test_a_round_that_brings_an_error_to_a_line_it_wrapped_is_undone(self):
        self.assertTrue(self.undone(self.error(4, "expected expression")))
        # with the error the entry had still there
        self.assertTrue(self.undone(self.first + self.error(4, "expected expression")))

    def test_a_round_that_brings_an_error_inside_the_helper_is_undone(self):
        # the error is in the shim; the note of the instantiation names the helper
        shim = "/repo/include/metal_stdlib:75:83: error: __builtin_bit_cast source type 'const __constant Seg' is not trivially copyable\n"
        note = f"{self.path}:9:19: note: in instantiation of function template specialization 'metal::m2v_constant_value<Seg>' requested here\n"
        self.assertTrue(self.undone(shim + note))
        self.assertTrue(self.undone(self.error(9, "no matching function for call to 'm2v_constant_value'")))

    def test_a_round_is_kept_when_the_errors_after_it_are_not_its_own(self):
        kept = {
            "the next copy on the same line": diagnostic([(4, 3, 4, 8)], line=4, file=str(self.path)),
            "an error on another line": self.error(5, "use of undeclared identifier 'x'"),
            "an error in a header without the helper": "/repo/include/metal_stdlib:75:83: error: unknown type name 'Seg'\n",
            "a source line that shows the helper": self.error(5, "use of undeclared identifier 'x'", notes=("    5 |   x = m2v_constant_value(segs[i]);",)),
        }
        for name, after in kept.items():
            with self.subTest(name):
                self.path.write_text(TEXT)
                self.assertFalse(self.undone(after))
                self.assertIn("m2v_constant_value(segs[i])", self.path.read_text())

    def test_an_error_the_line_already_had_does_not_undo_the_round(self):
        old = self.error(4, "use of undeclared identifier 'x1'")
        again = self.error(4, "use of undeclared identifier 'x2'")       # the same message but for its number
        cc = Compiler(self.path, [(1, self.first + old), (1, self.first + old), (1, again), (1, again)])
        self.assertEqual(constant_copy.compile(self.path, cc), (1, again, 1))

    def test_an_error_another_line_had_is_new_at_the_wrapped_line(self):
        # the message is one the compile already had, but at line 2: at line 4 the round brought it
        old = self.error(2, "use of undeclared identifier 'x'")
        new = self.error(4, "use of undeclared identifier 'x'")
        cc = Compiler(self.path, [(1, self.first + old), (1, self.first + old), (1, old + new)])
        self.assertEqual(constant_copy.compile(self.path, cc), (1, self.first + old, 0))
        self.assertEqual(self.path.read_text(), TEXT)

    def test_only_the_last_round_is_undone(self):
        bad = self.error(5, "expected expression")
        cc = Compiler(self.path, [(1, self.first), (1, self.first), (1, self.second), (1, bad), (1, "plain")])
        self.assertEqual(constant_copy.compile(self.path, cc), (1, "plain", 1))
        self.assertEqual(self.path.read_text(), self.wrapped_once)
        self.assertEqual(cc.answers, [])


# The host program: the kernel once per row, and two rows past the last one, which must write nothing.
DRIVER = r"""
#include <cstdio>
#include <cstdlib>
#include <vector>
typedef unsigned uint;
struct CopyArgs { uint rows; float scale; float bias[2]; };
struct Segment { uint first; unsigned short count; unsigned short gain; };   // gain: the bits of a half
extern "C" void constant_struct_copy(const float* x, float* out, const CopyArgs* args, const Segment* segs, uint row);
extern "C" void every_address_space(const Segment* constant_seg, Segment* device_seg, uint* out);
extern "C" void every_shape(const Segment* segs, uint* out, uint pick);
enum { SHAPES = 10 };

int main(int argc, char** argv) {
  if (argc < 3) return 2;
  const uint rows = std::atoi(argv[1]), n = std::atoi(argv[2]);
  CopyArgs args;
  std::vector<Segment> segs(rows + 2);
  std::vector<float> x(n), out((rows + 2) * 4, -1.0f);
  if (std::fread(&args, sizeof args, 1, stdin) != 1) return 3;
  if (std::fread(segs.data(), sizeof(Segment), segs.size(), stdin) != segs.size()) return 3;
  if (std::fread(x.data(), sizeof(float), n, stdin) != n) return 3;
  for (uint row = 0; row < rows + 2; row++) constant_struct_copy(x.data(), out.data(), &args, segs.data(), row);
  std::fwrite(out.data(), sizeof(float), out.size(), stdout);
  uint spaces[8];
  Segment device_seg = segs[1];
  every_address_space(segs.data(), &device_seg, spaces);
  std::fwrite(spaces, sizeof(uint), 8, stdout);
  uint shapes[2][SHAPES];
  for (uint pick = 0; pick < 2; pick++) every_shape(segs.data(), shapes[pick], pick);
  std::fwrite(shapes, sizeof(uint), 2 * SHAPES, stdout);
  return 0;
}
"""

# m2v_constant_value() on an object of each address space, through one template line. The driver never writes this call for an object outside
# `constant` memory, but a template it wraps can be instantiated for one.
SPACES = r"""
template <typename P> static uint first_and_count(P p) {
  const Segment s = m2v_constant_value(*p);
  return s.first * 65536u + (uint)s.count;
}
kernel void every_address_space(constant Segment* constant_seg, device Segment* device_seg, device uint* out) {
  threadgroup Segment shared;
  shared.first = 11u; shared.count = 12; shared.gain = 1.0h;
  Segment mine;
  mine.first = 21u; mine.count = 22; mine.gain = 1.0h;
  // the value has the struct's type, without the address space of the object it was read from
  static_assert(__is_same(decltype(m2v_constant_value(*constant_seg)), Segment), "constant");
  static_assert(__is_same(decltype(m2v_constant_value(*device_seg)), Segment), "device");
  static_assert(__is_same(decltype(m2v_constant_value(shared)), Segment), "threadgroup");
  static_assert(__is_same(decltype(m2v_constant_value(mine)), Segment), "thread");
  out[0] = first_and_count(constant_seg);
  out[1] = first_and_count(device_seg);
  out[2] = first_and_count(&shared);
  out[3] = first_and_count(&mine);
  // the value is a copy: changing it leaves the object alone
  Segment copy = m2v_constant_value(*device_seg);
  copy.first += 100u;
  out[4] = copy.first;
  out[5] = device_seg->first;
  out[6] = (uint)(m2v_constant_value(constant_seg[1]).gain == 2.0h);
  out[7] = sizeof(m2v_constant_value(*constant_seg));
}
"""

# The other ways a kernel can write the copy. The driver's corpus has the initializer, the argument and the returned value; these are here so
# that each shape clang reports is one the pass turns into a correct copy, or leaves.
SHAPES = r"""
#define M2V_TEST_RECORD(p, i) p[i]
struct Wide { uint n; Segment inner; };
constant Wide WIDE = {7u, {41u, 9, 1.0h}};
struct Holder {
  Segment s;
  uint n;
  Holder(constant Segment* segs, uint i) : s(segs[i]), n(i) {}
};
static Segment by_return(constant Segment* segs, uint i) { return segs[i]; }
static uint packed(Segment s) { return s.first * 65536u + (uint)s.count; }
static uint by_default(Segment s = FIXED[1]) { return packed(s); }
kernel void every_shape(constant Segment* segs, device uint* out, uint pick) {
  Segment assigned;
  assigned.first = 99u;
  assigned = segs[0];
  Segment chosen = pick ? segs[1] : segs[2];
  Segment direct(segs[1]);
  Segment braced{segs[2]};
  out[0] = packed(assigned);
  out[1] = packed(chosen);
  out[2] = packed(direct);
  out[3] = packed(braced);
  out[4] = packed(by_return(segs, 3u));
  // the operand is evaluated once: two copies move the index by two
  uint i = 0u;
  const Segment first = segs[i++];
  const Segment second = segs[i++];
  out[5] = packed(second) - packed(first) + i * 0x10000000u;
  out[6] = packed(Holder(segs, 3u).s);
  out[7] = packed(M2V_TEST_RECORD(segs, 2u));
  out[8] = by_default() + packed(WIDE.inner) * 256u;
  /* @WIDE_COMMENT@ */	const Segment late = segs[3]; out[9] = packed(
      segs[1]
  ) ^ packed(late);
}
"""

# a comment that takes more bytes than characters, in a file that stays ASCII
SHAPES = SHAPES.replace("@WIDE_COMMENT@", "caf\u00e9 \u2014")

# Copies the pass cannot make, each with the text it must leave as it found it.
LEFT = {
    "a lambda that captures the object": r"""
#include <metal_stdlib>
using namespace metal;
struct Seg { uint a; };
kernel void k(device uint* out, constant Seg& one) {
  auto get = [=]() { return one.a; };
  out[0] = get();
}
""",
    "a range-for over a table": r"""
#include <metal_stdlib>
using namespace metal;
struct Seg { uint a; };
constant Seg TABLE[2] = {{1u}, {3u}};
kernel void k(device uint* out) {
  uint t = 0u;
  for (const Seg s : TABLE) t += s.a;
  out[0] = t;
}
""",
    "a copy inside a macro": r"""
#include <metal_stdlib>
using namespace metal;
struct Seg { uint a; };
#define LOAD(i) const Seg s = segs[i];
kernel void k(device uint* out, constant Seg* segs) {
  LOAD(1u)
  out[0] = s.a;
}
""",
    "a struct with a copy constructor of its own": r"""
#include <metal_stdlib>
using namespace metal;
struct Seg { uint a; Seg() = default; Seg(const Seg& o) : a(o.a + 1u) {} };
kernel void k(device uint* out, constant Seg* segs) {
  const Seg s = segs[0];
  out[0] = s.a;
}
""",
}

HOST_FLAGS = ["--target=x86_64-unknown-linux-gnu", "-x", "cl", "-cl-std=clc++2021", "-Xclang", "-finclude-default-header",
              "-cl-ext=-__opencl_c_generic_address_space", "-O1", "-fPIC", "-w", f"-I{ROOT / 'include'}"]
FIXED = ((3, 2, 0.5), (5, 4, 4.0))     # the table of the case
GAINS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def half_bits(v):
    return struct.unpack("<H", struct.pack("<e", v))[0]


def reference(scale, bias, segs, x):
    """The four words of each row, as float32 bit patterns. Every intermediate is a whole number or a multiple of 1/4 below 2^24, exact in float32."""
    out = []
    for row, (first, count, gain) in enumerate(segs):
        total = sum(x[first:first + count])
        f_first, f_count, f_gain = FIXED[row & 1]
        words = (total * scale + bias[row & 1] + first,
                 total * gain + (count + 0) + bias[0],
                 total * gain + (count + 1) + bias[1],
                 (first + count * 64 + f_first * 1024 + (f_count + count) * 8192) + f_gain * 524288.0)
        for w in words:
            assert abs(w) < 2 ** 24 and w * 4 == int(w * 4), w
        out += words
    return struct.pack(f"<{len(out)}f", *out)


def rows_for(rows, n, seed):
    rnd = random.Random(seed)
    segs = []
    for _ in range(rows + 2):
        count = rnd.randrange(16)
        segs.append((rnd.randrange(min(64, n - count + 1)), count, rnd.choice(GAINS)))
    x = [float(rnd.randrange(-64, 65)) for _ in range(n)]
    return rnd.choice((0.5, 2.0, -4.0)), (float(rnd.randrange(-9, 10)), float(rnd.randrange(-9, 10))), segs, x


def host_compiler(clang, cl, obj=None):
    """run(flags) for constant_copy.compile(): the case for this machine."""
    def run(flags):
        tail = ["-c", str(cl), "-o", str(obj)] if obj else ["-fsyntax-only", str(cl)]
        r = subprocess.run([clang, *HOST_FLAGS, *flags, *tail], capture_output=True, text=True, timeout=300, check=False)
        return r.returncode, r.stdout + r.stderr
    return run


class Shim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        td = pathlib.Path(cls.dir.name)
        cls.clang, cxx = harness.tool("CLANG", "clang"), harness.tool("CXX", "c++")
        (td / "probe.cl").write_text("#include <metal_stdlib>\n")
        if host_compiler(cls.clang, td / "probe.cl")(())[0] and not os.environ.get("M2V_REQUIRE_E2E"):
            raise unittest.SkipTest(f"{cls.clang} cannot parse the shim")
        cls.cl = td / "k.cl"
        cls.cl.write_text(CASE.read_text() + SPACES + SHAPES)
        rc, out, cls.wrapped = constant_copy.compile(cls.cl, host_compiler(cls.clang, cls.cl, td / "k.o"))
        if rc:
            raise AssertionError(f"the case does not compile:\n{out[-3000:]}")
        (td / "driver.cpp").write_text(DRIVER)
        r = subprocess.run([cxx, "-O1", "-w", str(td / "driver.cpp"), str(td / "k.o"), "-o", str(td / "run")],
                           capture_output=True, text=True, timeout=300, check=False)
        if r.returncode:
            raise AssertionError(f"the driver does not link:\n{r.stderr[-3000:]}")
        cls.exe = td / "run"

    def run_case(self, rows, n, seed):
        scale, bias, segs, x = rows_for(rows, n, seed)
        data = struct.pack("<I3f", rows, scale, *bias)
        data += b"".join(struct.pack("<IHH", first, count, half_bits(gain)) for first, count, gain in segs)
        data += struct.pack(f"<{n}f", *x)
        r = subprocess.run([str(self.exe), str(rows), str(n)], input=data, capture_output=True, timeout=120, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        words = (rows + 2) * 4 * 4
        self.shapes = struct.unpack("<20I", r.stdout[words + 32:])
        return r.stdout[:words], reference(scale, bias, segs[:rows], x), struct.unpack("<8I", r.stdout[words:words + 32]), segs

    def test_every_word_is_the_reference(self):
        for rows, n, seed in ((1, 16, 1), (2, 64, 2), (7, 64, 3), (33, 80, 4), (64, 64, 5), (200, 79, 6)):
            with self.subTest(rows=rows, n=n, seed=seed):
                got, want, _, _ = self.run_case(rows, n, seed)
                self.assertEqual(got[:len(want)], want)
                # the two rows past args.rows: nothing written
                self.assertEqual(got[len(want):], struct.pack("<8f", *[-1.0] * 8))

    def test_the_inputs_reach_every_branch_of_the_reference(self):
        # both parities, an empty run, a full one, every gain: otherwise a field could be wrong and the words still agree
        _, _, _, segs = self.run_case(200, 79, 6)
        self.assertEqual({count for _, count, _ in segs} & {0, 15}, {0, 15})
        self.assertEqual({gain for _, _, gain in segs}, set(GAINS))
        self.assertGreater(len({first for first, _, _ in segs}), 30)

    def test_the_value_of_an_object_of_any_address_space(self):
        _, _, spaces, segs = self.run_case(4, 64, 9)
        (c_first, c_count, _), (d_first, d_count, _) = segs[0], segs[1]
        self.assertEqual(spaces[:4], (c_first * 65536 + c_count, d_first * 65536 + d_count, 11 * 65536 + 12, 21 * 65536 + 22))
        self.assertEqual(spaces[4:6], (d_first + 100, d_first))
        self.assertEqual(spaces[6], int(segs[1][2] == 2.0))
        self.assertEqual(spaces[7], 8)

    def test_a_gain_of_two_is_seen(self):
        # out[6] of every_address_space compares a field of a temporary: both answers have to occur
        seen = {self.run_case(4, 64, seed)[2][6] for seed in range(12)}
        self.assertEqual(seen, {0, 1})

    def test_every_shape_of_a_copy_gives_the_record(self):
        for seed in (11, 12, 13):
            with self.subTest(seed=seed):
                _, _, _, segs = self.run_case(4, 64, seed)
                word = [first * 65536 + count for first, count, _ in segs]
                self.assertEqual(len(set(word[:4])), 4, "the four records have to differ")
                # assigned, chosen, direct, braced, returned; `chosen` with pick 0 and with pick 1
                self.assertEqual(self.shapes[:5], (word[0], word[2], word[1], word[2], word[3]))
                self.assertEqual(self.shapes[10:15], (word[0], word[1], word[1], word[2], word[3]))
                # two copies of segs[i++]; a member initializer; a macro's result; a default argument and a member of a struct in
                # `constant` memory; a copy behind a tab and a comment that is longer in bytes than in characters, and one over three lines
                fixed, wide = 5 * 65536 + 4, 41 * 65536 + 9
                rest = ((word[1] - word[0] + 2 * 0x10000000) % 2 ** 32, word[3], word[2], (fixed + wide * 256) % 2 ** 32, word[1] ^ word[3])
                self.assertEqual(self.shapes[5:10], rest)
                self.assertEqual(self.shapes[15:], rest)

    def test_a_copy_the_pass_cannot_make_is_left(self):
        td = pathlib.Path(self.dir.name)
        for name, text in LEFT.items():
            with self.subTest(name):
                cl = td / "left.cl"
                cl.write_text(text)
                run = host_compiler(self.clang, cl)
                rc, out, wrapped = constant_copy.compile(cl, run)
                # the entry fails with the error it had, on the text it had
                self.assertEqual((rc, out, wrapped), (*run(()), 0))
                self.assertNotEqual(rc, 0)
                self.assertIn(constant_copy.MARK, out)
                self.assertEqual(cl.read_text(), text)

    def test_a_copy_is_wrapped_beside_an_error_the_pass_does_not_touch(self):
        # a table of a struct with a constructor cannot be written in `constant` memory at all; the copy out of it is still a copy
        td = pathlib.Path(self.dir.name)
        cl = td / "beside.cl"
        cl.write_text("""#include <metal_stdlib>
using namespace metal;
struct Seg { uint a; Seg(uint v) : a(v) {} };
constant Seg SEGS[1] = {{11u}};
kernel void k(device uint* out) { Seg s = SEGS[0]; out[0] = s.a; }
""")
        run = host_compiler(self.clang, cl)

        def errors(out):
            return [ln.split(" error: ")[1] for ln in out.splitlines() if " error: " in ln]

        before = errors(run(())[1])
        rc, out, wrapped = constant_copy.compile(cl, run)
        self.assertEqual((rc, wrapped), (1, 1))
        self.assertIn("Seg s = m2v_constant_value(SEGS[0]);", cl.read_text())
        # the table's error was there first and is all that is left
        self.assertEqual(len(before), 2)
        self.assertEqual(errors(out), before[:1])
        self.assertIn("'__constant Seg'", before[0])

    def test_the_copies_of_the_case_are_wrapped(self):
        # four by-value arguments, the row's record and the table's record in the kernel, the row's record in the template; and the shapes
        text = self.cl.read_text()
        tail = text[text.index("#define M2V_TEST_RECORD"):]
        wraps = sorted(re.findall(r"m2v_constant_value\(((?:[^()]|\([^()]*\))+)\)", tail))
        self.assertEqual(wraps, ["FIXED[1]", "M2V_TEST_RECORD(segs, 2u)", "WIDE.inner", "pick ? segs[1] : segs[2]", "segs[0]", "segs[1]", "segs[1]", "segs[2]",
                                 "segs[3]", "segs[i++]", "segs[i++]", "segs[i]", "segs[i]"])
        self.assertEqual(self.wrapped, 7 + len(wraps))
        self.assertEqual(sorted(re.findall(r"m2v_constant_value\(([^()]+)\)", text[:text.index("template <typename P>")])),
                         ["FIXED[row & 1u]", "args", "args", "args", "segs[row]", "segs[row]", "segs[row]"])

    def test_without_the_wrapping_the_case_does_not_compile(self):
        # the negative control: when clang copies these itself, the pass has nothing left to do and this test says so
        td = pathlib.Path(self.dir.name)
        (td / "plain.cl").write_text(CASE.read_text())
        rc, out = host_compiler(self.clang, td / "plain.cl")(())
        self.assertNotEqual(rc, 0)
        self.assertIn(constant_copy.MARK, out)
        self.assertIn("no matching constructor for initialization of", out)


# The driver's own entry point in a process of its own (it reads the tools from the environment when it is imported), with the number of rounds
# given: 0 is the driver without the wrapping.
PROBE = r"""
import json, pathlib, sys
sys.path.insert(0, sys.argv[1])
import constant_copy
if sys.argv[4] != "default":
    constant_copy.ROUNDS = int(sys.argv[4])
import m2v_sweep
row, paths = m2v_sweep.compile_entry(pathlib.Path(sys.argv[2]), "constant_struct_copy", outdir=pathlib.Path(sys.argv[3]), setname="cases")
cl = paths.get("cl")
print(json.dumps({"row": {k: row.get(k) for k in ("parse", "ir", "spv", "val", "error")}, "cl": pathlib.Path(cl).read_text() if cl else ""}))
"""


class FrontDoor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tools = {env: harness.tool(env, name) for env, name in (("CLANG", "clang"), ("OPT", "opt"), ("CLSPV", "clspv"),
                                                                 ("SPIRV_VAL", "spirv-val"))}
        if not all(tools.values()):
            raise unittest.SkipTest("needs CLANG, OPT, CLSPV and SPIRV_VAL")
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.tools = tools
        cls.env = dict(os.environ, **tools, PATH=os.pathsep.join([str(pathlib.Path(tools["SPIRV_VAL"]).parent), os.environ["PATH"]]))

    def probe(self, rounds):
        out = pathlib.Path(self.dir.name) / f"probe-{rounds}"
        r = subprocess.run([sys.executable, "-c", PROBE, str(ROOT / "sweep"), str(CASE), str(out), str(rounds)],
                           env=self.env, capture_output=True, text=True, timeout=600, check=False)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        return json.loads(r.stdout.splitlines()[-1])

    def test_m2v_compile_gives_a_module_spirv_val_accepts(self):
        td = pathlib.Path(self.dir.name) / "cli"
        r = subprocess.run([sys.executable, str(ROOT / "tools/m2v-compile"), "--msl", str(CASE), "--out", str(td), "--cache", str(td / "cache")],
                           env=self.env, capture_output=True, text=True, timeout=600, check=False)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        r = subprocess.run([self.tools["SPIRV_VAL"], "--target-env", "vulkan1.3", str(td / "constant_struct_copy.spv")],
                           capture_output=True, text=True, check=False)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_the_driver_wraps_the_copies_of_the_case(self):
        got = self.probe("default")
        self.assertEqual(got["row"], {"parse": "ok", "ir": "ok", "spv": "ok", "val": "ok", "error": ""})
        self.assertEqual(sorted(re.findall(r"m2v_constant_value\(([^()]*)\)", got["cl"])),
                         ["FIXED[row & 1u]", "args", "args", "args", "segs[row]", "segs[row]", "segs[row]"])

    def test_the_second_copy_of_a_call_shows_in_the_second_round(self):
        # affine(args, segs[row], ...): clang names `args`, and `segs[row]` only once `args` compiles
        one = self.probe(1)
        self.assertEqual(one["row"]["parse"], "FAIL")
        self.assertIn("no matching constructor for initialization of", one["row"]["error"])
        self.assertEqual(one["cl"].count("m2v_constant_value("), 6)
        self.assertEqual(self.probe(2)["row"]["val"], "ok")

    def test_without_the_rounds_the_case_stops_at_the_constructor(self):
        got = self.probe(0)
        self.assertEqual((got["row"]["parse"], got["row"]["val"]), ("FAIL", ""))
        self.assertIn("no matching constructor for initialization of", got["row"]["error"])
        self.assertNotIn("m2v_constant_value(", got["cl"])


if __name__ == "__main__":
    unittest.main()
