"""mul_overflow_check's pure rewrite: a 32-bit overflow check on a widened
product becomes a mul_hi compare; anything the table does not cover passes
through unchanged. No compiler, no GPU."""

import importlib.util
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "mul_overflow_check", HERE.parent / "mul_overflow_check.py")
pass_ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pass_)


def _mod(*lines):
    return "define spir_func i32 @f(i32 %a, i32 %b) {\n" + \
        "".join(f"  {ln}\n" for ln in lines) + "}\n"


class MulOverflowCheck(unittest.TestCase):
    def test_widened_product_ugt_becomes_mul_hi_ne(self):
        new, n = pass_.rewrite(_mod(
            "%az = zext i32 %a to i64",
            "%bz = zext i32 %b to i64",
            "%m = mul i64 %az, %bz",
            "%c = icmp ugt i64 %m, 4294967295",
            "ret i32 0",
        ))
        self.assertEqual(n, 1)
        self.assertIn("= call spir_func i32 @_Z6mul_hijj(i32 %a, i32 %b)", new)
        self.assertIn("%c = icmp ne i32 %mulhi.0, 0", new)
        self.assertIn("declare spir_func i32 @_Z6mul_hijj(i32, i32)", new)

    def test_uge_at_the_word_and_ult_crossing_to_it(self):
        for pred, const, want in (("uge", 2**32, "ne"), ("ult", 2**32, "eq")):
            new, n = pass_.rewrite(_mod(
                "%az = zext i32 %a to i64",
                "%m = mul i64 %az, %az",
                f"%c = icmp {pred} i64 %m, {const}",
            ))
            self.assertEqual(n, 1, (pred, const))
            self.assertIn(f"%c = icmp {want} i32 %mulhi.0, 0", new)

    def test_an_i16_factor_is_widened_before_the_call(self):
        new, n = pass_.rewrite(_mod(
            "%hz = zext i16 %h to i64",
            "%bz = zext i32 %b to i64",
            "%m = mul i64 %hz, %bz",
            "%c = icmp ugt i64 %m, 4294967295",
        ))
        self.assertEqual(n, 1)
        self.assertIn("= zext i16 %h to i32", new)
        self.assertIn("= call spir_func i32 @_Z6mul_hijj(i32 %mulhi.0.0, i32 %b)", new)

    def test_a_constant_at_or_above_the_sign_bit_prints_signed(self):
        new, n = pass_.rewrite(_mod(
            "%az = zext i32 %a to i64",
            "%m = mul i64 %az, 4000000000",
            "%c = icmp ugt i64 %m, 4294967295",
        ))
        self.assertEqual(n, 1)
        self.assertIn("= call spir_func i32 @_Z6mul_hijj(i32 %a, i32 -294967296)", new)

    def test_an_unlisted_constant_or_predicate_is_left_alone(self):
        src = _mod(
            "%az = zext i32 %a to i64",
            "%m = mul i64 %az, %az",
            "%c = icmp ugt i64 %m, 5",
            "%d = icmp sgt i64 %m, 4294967295",
        )
        new, n = pass_.rewrite(src)
        self.assertEqual(n, 0)
        self.assertIn("%c = icmp ugt i64 %m, 5", new)
        self.assertIn("%d = icmp sgt i64 %m, 4294967295", new)
        self.assertNotIn("_Z6mul_hijj", new)

    def test_a_non_zext_factor_fails_closed(self):
        new, n = pass_.rewrite(_mod(
            "%m = mul i64 %p, %q",
            "%c = icmp ugt i64 %m, 4294967295",
        ))
        self.assertEqual(n, 0)
        self.assertIn("%c = icmp ugt i64 %m, 4294967295", new)


if __name__ == "__main__":
    unittest.main()
