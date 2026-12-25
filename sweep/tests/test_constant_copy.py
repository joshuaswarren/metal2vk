"""sweep/constant_copy.py -- a reported span at the file end is skipped, not indexed.

offset() answers positions up to one past the last byte, so a diagnostic whose
range starts at the end column of a file without a trailing newline gives
a == len(text). _spans then indexed text[a] and died with IndexError instead of
treating the range as outside the text, which is what every other out-of-text
span does. The same guard keeps a zero-width or backwards range out of the
bracket checks.
"""
import importlib.util
import pathlib
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("constant_copy", HERE.parent / "constant_copy.py")
pass_ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pass_)

TEXT = "kernel void k() { S s = q; }"  # 28 columns, no trailing newline
PATH = "/tmp/k.cl"
NOTE = ("  note: candidate constructor (the implicit copy constructor) not viable: cannot bind "
        "reference in address space '__constant' to object in address space '__generic' in 1st argument")


def diag(range_):
    return ("%s:1:%d:%s: error: no matching constructor for initialization of 'const __private Slot'\n%s\n"
            % (PATH, int(range_.split("-")[0].split(":")[1]), "{" + range_ + "}", NOTE))


class Spans(unittest.TestCase):
    def test_a_range_at_the_file_end_is_skipped_not_indexed(self):
        # {1:29-1:29} resolves to (28, 28): the position one past the last
        # byte. text[28] used to raise IndexError.
        spans, _ = pass_._spans(TEXT, diag("1:29-1:29"), PATH)
        self.assertEqual(spans, [])

    def test_a_range_at_the_last_byte_wraps(self):
        # {1:25-1:26} is the "q" at offset 24, one byte wide inside the file
        spans, _ = pass_._spans(TEXT, diag("1:25-1:26"), PATH)
        self.assertEqual(spans, [(24, 25)])

    def test_rewrite_wraps_the_expression(self):
        out = pass_.rewrite(TEXT, diag("1:25-1:26"), PATH)
        self.assertEqual(out, "kernel void k() { S s = " + pass_.HELPER + "(q); }")

    def test_rewrite_of_no_span_is_none(self):
        self.assertIsNone(pass_.rewrite(TEXT, diag("1:29-1:29"), PATH))


if __name__ == "__main__":
    unittest.main()
