"""Validate the input and output SPIR-V and assert the exact rewrite shape."""

from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'bench'))
sys.path.insert(0, str(ROOT / 'sweep'))
from spv_radix import fold  # noqa: E402
from spv_radix_abba import assembly, counts  # noqa: E402


@unittest.skipUnless(all(shutil.which(t) for t in ('spirv-as', 'spirv-val', 'spirv-dis')),
                     'requires SPIRV-Tools')
class TestRadix(unittest.TestCase):
    def transform(self, src):
        with tempfile.TemporaryDirectory() as directory:
            original = Path(directory) / 'input.spv'
            candidate = Path(directory) / 'output.spv'
            subprocess.run(['spirv-as', '--target-env', 'vulkan1.3', '-', '-o', original],
                           input=src, text=True, check=True)
            before = original.read_bytes()
            after, n, dead = fold(before)
            candidate.write_bytes(after)
            for p in (original, candidate):
                subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', p], check=True)
            text = subprocess.check_output(['spirv-dis', '--raw-id', candidate], text=True)
        self.assertEqual(fold(after), (after, 0, 0))
        return before, after, n, dead, text

    def test_two_radices_prune_entire_coordinate_dag(self):
        before, after, n, dead, code = self.transform(assembly())
        self.assertEqual((n, dead), (1, 8))
        self.assertEqual((counts(before)['udiv'], counts(before)['umod']), (2, 2))
        self.assertEqual((counts(after)['udiv'], counts(after)['umod']), (0, 0))
        # Verify that the copy feeds the address, and its source is the
        # second loop phi (the original flat index, not the iteration count).
        phi = re.findall(r'(%\d+) = OpPhi', code)
        self.assertEqual(len(phi), 3)
        address_copy = re.search(r'(%\d+) = OpCopyObject %\d+ ' + re.escape(phi[1]) + r'\b', code)
        self.assertIsNotNone(address_copy)
        self.assertRegex(code, r'OpBitwiseAnd %\d+ ' + re.escape(address_copy[1]) + r'\b')

    def test_live_query_row_stays_available(self):
        before, after, n, dead, code = self.transform(assembly(keep_row=True))
        self.assertEqual((n, dead), (1, 2))
        self.assertEqual((counts(after)['udiv'], counts(after)['umod']), (2, 1))
        self.assertIn('OpBitwiseXor', code)
        self.assertEqual(counts(before)['function_ops'] - counts(after)['function_ops'], 2)

    def test_single_radix_and_commuted_operands(self):
        src = assembly().replace('%offset = OpIMul %u %row %T\n%flat = OpIAdd %u %offset %t',
                                 '%offset = OpIMul %u %T %h\n%flat = OpIAdd %u %t %offset')
        src = re.sub(r'^%(?:b|bh|row) =.*\n', '', src, flags=re.M)
        _, after, n, dead, _ = self.transform(src)
        self.assertEqual((n, dead), (1, 3))
        self.assertEqual((counts(after)['udiv'], counts(after)['umod']), (0, 1))

    def test_two_radices_commuted_across_blocks(self):
        src = assembly().replace('OpIMul %u %H %T', 'OpIMul %u %T %H').replace(
            '%row = OpIAdd %u %bh %h', '%row = OpIAdd %u %h %bh\nOpBranch %join\n%join = OpLabel').replace(
            'OpIMul %u %b %H', 'OpIMul %u %H %b').replace('OpIAdd %u %offset %t', 'OpIAdd %u %t %offset')
        _, _, n, dead, _ = self.transform(src)
        self.assertEqual((n, dead), (1, 8))

    def test_other_consumers_preserve_their_definitions(self):
        src = assembly().replace('%contrib = OpCopyObject %u %v', '%contrib = OpBitwiseXor %u %v %t')
        _, after, n, dead, _ = self.transform(src)
        self.assertEqual((n, dead), (1, 5))
        self.assertEqual((counts(after)['udiv'], counts(after)['umod']), (0, 2))

    def test_near_misses_are_byte_identical(self):
        changes = (
            ('OpUMod %u %rem %T', 'OpUMod %u %n %T'),  # different dividend
            ('OpUDiv %u %rem %T', 'OpUDiv %u %rem %H'),  # different radix
            ('OpIMul %u %H %T', 'OpIAdd %u %H %T'),    # wrong stride
            ('OpIMul %u %b %H', 'OpIMul %u %b %T'),    # wrong row scale
            ('OpUMod %u %rem %T', 'OpSRem %u %rem %T'),  # no signed arithmetic fold
            ('OpDecorate %gid', 'OpDecorate %flat RelaxedPrecision\nOpDecorate %gid'),
            ('%u = OpTypeInt 32 0', '%u = OpTypeInt 32 0\n%i = OpTypeInt 32 1'),
        )
        for old, new in changes:
            with self.subTest(new=new):
                before, after, n, dead, _ = self.transform(assembly().replace(old, new))
                self.assertEqual((after, n, dead), (before, 0, 0))


if __name__ == '__main__':
    unittest.main()
