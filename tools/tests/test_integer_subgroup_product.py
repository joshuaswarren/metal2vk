"""Exercise the opt-in shim and patched producer, not the GLSL surrogate."""

import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest

import test_coopmat_epilogue as harness
import test_m2v_run as runner

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'bench'))
from subgroup_product_abba import LOCAL, MASK, check_output  # noqa: E402

PROBE = '''#include <metal_stdlib>
using namespace metal;
[[kernel]] void product_probe(device const uint2* in [[buffer(0)]],
                              device uint* out [[buffer(1)]],
                              uint idx [[thread_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  const uint2 x = in[idx];
  uint product = 0u, inclusive = 0u, exclusive = 0u;
  if (x.y) {
    product = simd_product(x.x);
    inclusive = simd_prefix_inclusive_product(x.x);
    exclusive = as_type<uint>(simd_prefix_exclusive_product(as_type<int>(x.x)));
  }
  out[5u * idx] = sg;
  out[5u * idx + 1u] = lane;
  out[5u * idx + 2u] = product;
  out[5u * idx + 3u] = inclusive;
  out[5u * idx + 4u] = exclusive;
}
'''


def compile_spv(base, src, native):
    tools = {'CLANG': 'clang', 'OPT': 'opt', 'CLSPV': 'clspv', 'SPIRV_VAL': 'spirv-val', 'SPIRV_DIS': 'spirv-dis'}
    env = {**os.environ, **{k: harness.tool(k, v) for k, v in tools.items()},
           'M2V_DEFS': '-DM2V_NATIVE_INTEGER_SUBGROUP_PRODUCTS' if native else ''}
    p = subprocess.run([sys.executable, str(ROOT / 'tools/m2v-compile'), '--msl', str(src),
                        '--out', str(base / 'out'), '--cache', str(base / 'cache'), '--json', '--timeout', '120'],
                       env=env, capture_output=True, text=True, timeout=180, check=False)
    if p.returncode:
        raise AssertionError(p.stdout + p.stderr)
    mod = json.loads(p.stdout.strip().splitlines()[-1])
    asm = subprocess.check_output([env['SPIRV_DIS'], mod['spv']], text=True, timeout=30)
    return mod, asm


class IntegerSubgroupProductTests(unittest.TestCase):
    def test_all_group_modes_and_sparse_signed_unsigned_parity(self):
        if not runner.LVP:
            if os.environ.get('M2V_REQUIRE_E2E'):
                self.fail('lavapipe ICD unavailable')
            self.skipTest('lavapipe ICD unavailable')
        harness.tool('CC', 'cc')
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            source_dir = base / 'src'
            source_dir.mkdir()
            src = source_dir / 'product.metal'
            src.write_text(PROBE, encoding='utf-8')
            # Give one lane per participating workgroup a large signed
            # factor. Other factors are 0 or ±1, so signed intermediate
            # products are representable regardless of subgroup mapping.
            # The sparse workgroup tests the first active lane's identity.
            groups = 3
            n = groups * LOCAL
            large = {0: 0x40000000, 2 * LOCAL: 0xC0000000}
            values = [(large.get(i, (MASK, 1, MASK, 0, 1)[i % 5]),
                       int(i < LOCAL or (i >= 2 * LOCAL and i % 3 != 1))) for i in range(n)]
            inp, blank, result = (base / f'{name}.bin' for name in ('input', 'blank', 'output'))
            inp.write_bytes(b''.join(struct.pack('<II', *v) for v in values))
            blank.write_bytes(bytes(n * 20))
            ordinary, portable = compile_spv(base / 'portable', src, False)
            optimized, native = compile_spv(base / 'native', src, True)
            self.assertIn('OpGroupNonUniformBallot ', portable)
            self.assertIn('OpGroupNonUniformShuffle ', portable)
            self.assertNotIn('OpGroupNonUniformIMul', portable)
            self.assertIn('OpCapability GroupNonUniformArithmetic', native)
            self.assertCountEqual(re.findall(r'OpGroupNonUniformIMul\s+%\S+\s+%\S+\s+(\w+)', native),
                                  ['Reduce', 'InclusiveScan', 'ExclusiveScan'])
            self.assertNotIn('OpGroupNonUniformShuffle', native)
            self.assertNotIn('OpGroupNonUniformBallot', native)
            self.assertGreater(len(portable.splitlines()), len(native.splitlines()))
            exe = runner.build(td)
            self.assertIsNotNone(exe, 'could not build m2v-run (install libvulkan-dev)')
            env = {**os.environ, 'VK_ICD_FILENAMES': str(runner.LVP), 'M2V_DEV': '0'}
            outputs = []
            for mod in (ordinary, optimized):
                p = subprocess.run([str(exe), mod['spv'], mod['name'], str(groups), '1', '1', '--local', str(LOCAL), '1', '1',
                                    '--no-timestamps', '--buf', str(inp), '--buf', str(blank), '--dump', f'1:{result}'],
                                   env=env, text=True, capture_output=True, timeout=30, check=False)
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                outputs.append(result.read_bytes())
                check_output(outputs[-1], values, 1)
            self.assertEqual(*outputs)


if __name__ == '__main__':
    unittest.main()
