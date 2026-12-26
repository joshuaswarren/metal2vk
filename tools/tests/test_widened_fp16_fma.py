"""Verify exact-product FP16 MACs in LLVM, captured MLX SPIR-V and Vulkan."""

import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import test_coopmat_epilogue as harness
import test_m2v_run as runner
from test_relative_shuffle import opcodes
from test_subgroup_lanes import LLVM_IR

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'sweep'))
from widened_fp16_fma import fold

SWITCH = '-DM2V_WIDENED_FP16_FMA'
NORM = ROOT / 'sweep/mlx-batch/vlmA/short_block_hc_normalized_norm_fp16_fp16_h4_d4096_i2_he1_ne1000.metal'
IR = '''\
define float @scalar(half %x, half %y, i1 %again) {
entry:
  %a = fpext half %x to float
  %b = fpext half %y to float
  br label %loop
loop:
  %acc = phi float [ 0.000000e+00, %entry ], [ %next, %loop ]
  %mul = fmul float %a, %b
  %next = fadd float %acc, %mul
  br i1 %again, label %loop, label %exit
exit:
  ret float %next
}

define <4 x float> @vector(<4 x half> %x, <4 x half> %y, <4 x half> %z) {
  %1 = fpext <4 x half> %x to <4 x float>
  %2 = fpext <4 x half> %y to <4 x float>
  %3 = fpext <4 x half> %z to <4 x float>
  %4 = fmul <4 x float> %1, %2
  %5 = fadd <4 x float> %4, %3
  ret <4 x float> %5
}
'''

PROBE = '''\
[[kernel]] void four_macs(const device half4* a [[buffer(0)]],
                          const device half4* b [[buffer(1)]],
                          const device half4* bias [[buffer(2)]],
                          device float4* out [[buffer(3)]],
                          uint3 gid [[thread_position_in_grid]]) {
  uint i = gid.x;
  float4 acc = float4(bias[i]);
  float4 p0 = float4(a[4*i]) * float4(b[4*i]);
  acc += p0;
  float4 p1 = float4(a[4*i+1]) * float4(b[4*i+1]);
  acc += p1;
  float4 p2 = float4(a[4*i+2]) * float4(b[4*i+2]);
  acc += p2;
  float4 p3 = float4(a[4*i+3]) * float4(b[4*i+3]);
  acc += p3;
  out[i] = acc;
}
'''


def ir_counts(ir):
    return (len(re.findall(r'= fmul\b', ir)), len(re.findall(r'= fadd\b', ir)),
            len(re.findall(r'= (?:tail )?call [^\n]*@llvm\.fmuladd\.', ir)))


def fmas(asm):
    return len(re.findall(r'\bOpExtInst\s+%\S+\s+%\S+\s+Fma\s+', asm))


class LLVM(unittest.TestCase):
    def test_scalar_phi_and_vector_with_numbered_arguments(self):
        opt = harness.tool('OPT', 'opt')
        changed, count = fold(IR)
        self.assertEqual(count, 2)
        self.assertIn('@llvm.fmuladd.v4f32(<4 x float> %1, <4 x float> %2, <4 x float> %3)', changed)
        self.assertIn('@llvm.fmuladd.f32(float %a, float %b, float %acc)', changed)
        for text in (IR, changed):
            subprocess.run([opt, '-passes=verify', '-disable-output', '-'], input=text, text=True, check=True, timeout=20)
        cleaned = subprocess.check_output([opt, '-passes=function(dce),verify', '-S', '-', '-o', '-'],
                                          input=changed, text=True, timeout=20)
        self.assertEqual(ir_counts(IR), (2, 2, 0))
        self.assertEqual(ir_counts(cleaned), (0, 0, 2))
        print('LLVM function arithmetic: 4 -> 2 instructions (2 fmul + 2 fadd -> 2 fmuladd)', flush=True)
        self.assertEqual(fold(cleaned), (cleaned, 0))

    def test_unknown_seed_and_shared_or_wider_products_are_untouched(self):
        loop = IR.split('\n\ndefine')[0]
        variants = (
            loop.replace('i1 %again', 'i1 %again, float %arbitrary').replace('0.000000e+00', '%arbitrary'),
            loop.replace('ret float %next', 'ret float %mul'),
            loop.replace('fpext half %x', 'fpext bfloat %x').replace('half %x, half', 'bfloat %x, half'),
            loop.replace('%next = fadd float', '%next = fadd fast float'),
            loop.replace('i1 %again) {', 'i1 %again) strictfp {'),
        )
        for ir in variants:
            with self.subTest(ir=ir):
                self.assertEqual(fold(ir), (ir, 0))

    def test_lane_extracted_after_widening_and_ineligible_phi_arm(self):
        loop = IR.split('\n\ndefine')[0].replace('@scalar(half %x', '@scalar(<4 x half> %x')
        # Replace the full original scalar extension; no arithmetic conversion is invented.
        loop = loop.replace('%a = fpext half %x to float',
                            '%wide = fpext <4 x half> %x to <4 x float>\n  %a = extractelement <4 x float> %wide, i64 3')
        self.assertEqual(fold(loop)[1], 1)
        self.assertEqual(fold(loop.replace('[ %next, %loop ]', '[ 0x3D00000000000000, %loop ]'))[1], 0)


def environment(on):
    tools = (('CLANG', 'clang'), ('OPT', 'opt'), ('CLSPV', 'clspv'), ('SPIRV_VAL', 'spirv-val'), ('SPIRV_DIS', 'spirv-dis'))
    return dict(os.environ, **{k: harness.tool(k, v) for k, v in tools},
                M2V_OPT='-O0 -Xclang -disable-O0-optnone -ffp-contract=off',
                M2V_NATIVE_BUILTINS='none', M2V_DEFS=SWITCH if on else '')


def build_pair(work, src, entry=None):
    if entry is None:
        entry = re.search(r'\[\[kernel\]\] void (\w+)\(', src.read_text())[1]
    ir, spv, asm = [], [], []
    for i in range(2):
        env = environment(bool(i))
        ll = subprocess.check_output([sys.executable, '-c', LLVM_IR, str(ROOT / 'sweep'), str(src),
                                      str(work / f'ir{i}'), entry], env=env, text=True, timeout=180)
        subprocess.run([env['OPT'], '-passes=verify', '-disable-output', '-'], input=ll,
                       text=True, check=True, timeout=30)
        ir.append(ll)
        result = subprocess.run([sys.executable, str(ROOT / 'tools/m2v-compile'), '--msl', str(src),
                                 '--name', entry, '--out', str(work / f'out{i}'), '--cache', str(work / 'cache'),
                                 '--timeout', '180', '--json'], env=env, text=True, capture_output=True, timeout=240)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)
        status = json.loads(result.stdout.strip().splitlines()[-1])
        spv.append(status['spv'])
        subprocess.run([env['SPIRV_VAL'], '--target-env', 'vulkan1.3', spv[-1]], check=True, timeout=30)
        asm.append(subprocess.check_output([env['SPIRV_DIS'], '--no-color', spv[-1]], text=True, timeout=30))
    return ir, spv, asm


class Vulkan(unittest.TestCase):
    def assert_mac_reduction(self, label, ir, asm, minimum):
        old_ir, new_ir = map(ir_counts, ir)
        ir_sites = new_ir[2] - old_ir[2]
        self.assertGreaterEqual(ir_sites, minimum)
        self.assertEqual((old_ir[0] - new_ir[0], old_ir[1] - new_ir[1]), (ir_sites, ir_sites))
        old, new = map(opcodes, asm)
        sites = fmas(asm[1]) - fmas(asm[0])
        self.assertGreaterEqual(sites, minimum)
        self.assertEqual((old['OpFMul'] - new['OpFMul'], old['OpFAdd'] - new['OpFAdd']), (sites, sites))
        self.assertEqual((old['OpLoad'], old['OpStore']), (new['OpLoad'], new['OpStore']))
        print(f'{label}: LLVM {sum(old_ir)} -> {sum(new_ir)} MAC ops; '
              f'SPIR-V {2 * sites} -> {sites} contracted MAC ops; '
              f'{sum(old.values())} -> {sum(new.values())} total instructions', flush=True)

    def test_captured_mlx_norm_counts(self):
        with tempfile.TemporaryDirectory() as td:
            ir, _, asm = build_pair(Path(td), NORM)
        self.assert_mac_reduction('Captured MLX short-block FP16 RMS', ir, asm, 2)

    def test_four_lane_fp16_inputs_match_cpu_and_baseline(self):
        harness.tool('CC', 'cc')
        if not runner.LVP:
            if os.getenv('M2V_REQUIRE_E2E'):
                self.fail('lavapipe required (install mesa-vulkan-drivers)')
            self.skipTest('lavapipe ICD unavailable')
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            src = work / 'four.metal'
            src.write_text(PROBE)
            ir, spv, asm = build_pair(work, src, 'four_macs')
            self.assert_mac_reduction('Four-lane FP16 MAC fixture', ir, asm, 4)
            self.assertIn('@llvm.fmuladd.v4f32', ir[1])

            rng = random.Random(143)
            local, fields, steps = 32, 4, 4
            n = local * fields
            finite = [0.0, -0.0, 2**-24, -(2**-24), 2**-14, 65504., -65504., 1., -1.]
            def from_half_bits(bits):
                return struct.unpack('<e', struct.pack('<H', bits))[0]

            inputs = finite + [from_half_bits(rng.randrange(65536)) for _ in range(2048)]
            inputs = [x for x in inputs if math.isfinite(x)]
            a = [rng.choice(inputs) for _ in range(n * steps)]
            b = [rng.choice(inputs) for _ in range(n * steps)]
            bias = [rng.choice(inputs) for _ in range(n)]
            # Cancellation, signed zeros, min subnormal products, and max finite products.
            a[:4], b[:4], bias[:4] = [1., -0., 2**-24, 65504.], [-1., -0., 2**-24, 65504.], [1., -0., 0., 0.]
            a[4:16] = b[4:16] = [0.] * 12
            paths = [work / f'buf{i}' for i in range(4)]
            for path, data in zip(paths, (a, b, bias)):
                path.write_bytes(struct.pack(f'<{len(data)}e', *data))
            paths[-1].write_bytes(bytes(4 * n))
            expected = []
            for i, v in enumerate(bias):
                row, lane = divmod(i, fields)
                for j in range(steps):
                    idx = (row * steps + j) * fields + lane
                    v = struct.unpack('<f', struct.pack('<f', v + a[idx] * b[idx]))[0]
                expected.append(v)
            oracle = struct.pack(f'<{n}f', *expected)
            exe = runner.build(td)
            self.assertIsNotNone(exe, 'could not build m2v-run')
            env = dict(os.environ, VK_ICD_FILENAMES=str(runner.LVP), M2V_DEV='0')
            for i, module in enumerate(spv):
                dest = work / f'result{i}'
                args = [str(exe), module, 'four_macs', '1', '1', '1', '--local', str(local), '1', '1', '--no-timestamps']
                for path in paths:
                    args += ['--buf', str(path)]
                run = subprocess.run(args + ['--dump', f'3:{dest}'], env=env, capture_output=True, text=True, timeout=60)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertTrue(dest.read_bytes() == oracle, f'arm {i} differs from serial FP32 rounding')


if __name__ == '__main__':
    unittest.main()
