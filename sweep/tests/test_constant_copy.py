"""constant_copy's diagnostic parsing and wrapping: only clang diagnostics of
the exact failed-copy and incompatible-operand shapes act, only in the file
being compiled, and anything not one expression is skipped. Pure stdlib."""

import importlib.util
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "constant_copy", HERE.parent / "constant_copy.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

_COPY_DIAG = (
    "k.cl:9:16:{9:16-9:24}: error: no matching constructor for initialization of"
    " 'const __private Slot'\n"
    "k.cl:9:16: note: candidate constructor (the implicit copy constructor)"
    " not viable: cannot bind reference in address space '__constant' to"
    " object in address space '__generic' in 1st argument\n")
_COND_DIAG = ("k.cl:6:29:{6:29-6:31}{6:66-6:87}: error: incompatible operand"
              " types ('const __global bfloat4' and 'bfloat4')\n")
_MACRO_DIAG = _COND_DIAG.replace("{6:29-6:31}{6:66-6:87}", "{6:29-6:63}{6:29-6:63}")


class FailedCopies(unittest.TestCase):
    def test_a_failed_copy_reports_its_expression_range(self):
        self.assertEqual(cc.failed_copies(_COPY_DIAG, "k.cl"), [(9, 16, 9, 24)])

    def test_a_conditional_wraps_only_the_qualified_operand(self):
        # 'const __global bfloat4' names an object; the bare 'bfloat4' operand
        # is already a value of the class and must not be wrapped
        self.assertEqual(cc.failed_copies(_COND_DIAG, "k.cl"), [(6, 29, 6, 31)])

    def test_a_macro_written_conditional_is_left_alone(self):
        # both operands carry the macro call's range: no operand to wrap
        self.assertEqual(cc.failed_copies(_MACRO_DIAG, "k.cl"), [])

    def test_a_lambda_capture_and_a_foreign_file_are_ignored(self):
        lam = ("k.cl:3:9:{3:9-3:20}: error: no matching constructor for"
               " initialization of '__constant Slot'\n"
               "k.cl:3:20: note: candidate constructor (the implicit copy"
               " constructor) not viable: cannot bind reference in address"
               " space '__constant' to object in address space '__generic' in"
               " 1st argument\n")
        self.assertEqual(cc.failed_copies(lam, "k.cl"), [])
        self.assertEqual(cc.failed_copies(_COPY_DIAG, "other.cl"), [])


class Shapes(unittest.TestCase):
    def test_one_expression_and_its_refusals(self):
        self.assertTrue(cc._one_expression("slots[i]"))
        self.assertFalse(cc._one_expression("a; b"))
        self.assertFalse(cc._one_expression("(x+"))

    def test_rewrite_wraps_the_named_range_exactly_once(self):
        text = "// pad\n" * 8 + "const Slot s = slots[i];\n"
        new = cc.rewrite(text, _COPY_DIAG, "k.cl")
        self.assertIsNotNone(new)
        self.assertEqual(new.count(cc.HELPER + "("), 1)
        self.assertIn(f"{cc.HELPER}(slots[i])", new)
        self.assertEqual(len(new.split("\n")), len(text.split("\n")))

    def test_ranges_off_the_text_are_skipped(self):
        text = "int main() { return 0; }\n"
        self.assertIsNone(cc.rewrite(text, _COPY_DIAG, "k.cl"))


if __name__ == "__main__":
    unittest.main()
