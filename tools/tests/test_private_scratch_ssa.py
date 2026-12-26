"""Dynamic private scratch: LLVM verifier, captured MLX counts, Vulkan execution."""

import json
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
from private_scratch_ssa import promote

FLAG = '-DM2V_PRIVATE_SCRATCH_SSA'
CAPTURE = ROOT / 'sweep/mlx-batch/bitlinear_matmul.metal'
CLEAN = 'function(mem2reg,instsimplify,dce),verify'
LLVM = '''\
target datalayout = "e-p:32:32-i64:64-n8:16:32:64"
target triple = "spir-unknown-unknown"

declare void @llvm.memset.p0.i32(ptr, i8, i32, i1)

define float @scratch(i32 %seed, i32 %n, float %inc) {
entry:
  %array = alloca [4 x float], align 4
  call void @llvm.memset.p0.i32(ptr align 4 %array, i8 0, i32 16, i1 false)
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %sum = add i32 %seed, %i
  %lane = and i32 %sum, 3
  %ptr = getelementptr inbounds [4 x float], ptr %array, i32 0, i32 %lane
  %old = load float, ptr %ptr, align 4
  %val = fadd float %old, %inc
  store float %val, ptr %ptr, align 4
  %next = add i32 %i, 1
  %again = icmp ult i32 %next, %n
  br i1 %again, label %loop, label %exit
exit:
  %out = load float, ptr %array, align 4
  ret float %out
}
'''

PROBE = '''\
[[kernel]] void slot_accumulate(device uint* io [[buffer(0)]], uint3 gid [[thread_position_in_grid]]) {
  uint i = gid.x;
  uint n = io[2*i] & 31u;
  uint perm = io[2*i+1] & 3u;
  float scratch[4] = {0.0f};
  for (uint j = 0; j < n; ++j) {
    uint lane = (j * 3u + perm) & 3u;
    scratch[lane] += float((j & 3u) + 1u);
  }
  float result = scratch[perm] * 8192.0f + scratch[(perm + 1u) & 3u] * 256.0f
              + scratch[(perm + 2u) & 3u] * 16.0f + scratch[(perm + 3u) & 3u];
  io[64u+i] = as_type<uint>(result);
}
'''


def llvm_counts(ir):
    return (len(re.findall(r'= alloca\b', ir)), len(re.findall(r'= load\b', ir)),
            len(re.findall(r'^\s*store\b', ir, re.M)))


def private_counts(asm):
    types = set(re.findall(r'^\s*(%\S+) = OpTypePointer Function\b', asm, re.M))
    ptrs = {result for result, ty in re.findall(
        r'^\s*(%\S+) = Op(?:Variable|AccessChain|InBoundsAccessChain|PtrAccessChain|InBoundsPtrAccessChain|CopyObject|Phi|Select|FunctionParameter)\s+(%\S+)\b',
        asm, re.M) if ty in types}
    return (len(re.findall(r' = OpVariable %\S+ Function\b', asm)),
            sum(p in ptrs for p in re.findall(r' = OpLoad %\S+ (%\S+)', asm)),
            sum(p in ptrs for p in re.findall(r'^\s*OpStore (%\S+)', asm, re.M)))


class LLVMVerifier(unittest.TestCase):
    def test_loop_carried_vector_eliminates_loads_stores_and_alloca(self):
        opt = harness.tool('OPT', 'opt')
        rewritten, count = promote(LLVM)
        self.assertEqual(count, 1)
        self.assertIn('insertelement <4 x float>', rewritten)
        for text in (LLVM, rewritten):
            subprocess.run([opt, '-passes=verify', '-disable-output', '-'], input=text,
                           text=True, check=True, timeout=30)
        clean = subprocess.check_output([opt, f'-passes={CLEAN}', '-S', '-', '-o', '-'],
                                        input=rewritten, text=True, timeout=30)
        subprocess.run([opt, '-passes=verify', '-disable-output', '-'], input=clean, text=True, check=True, timeout=30)
        self.assertRegex(clean, r'phi <4 x float>')
        self.assertEqual(llvm_counts(LLVM), (1, 2, 1))
        self.assertEqual(llvm_counts(clean), (0, 0, 0))
        self.assertEqual(promote(clean), (clean, 0))
        print('LLVM dynamic 4-lane scratch (alloca, load, store): (1, 2, 1) -> (0, 0, 0)', flush=True)

    def test_refuses_escaping_observable_or_incompatible_scratch(self):
        before_rets = (
            'call void @unknown(ptr %array)',
            'call void @unknown(ptr %"array")',
            'call void @unknown(ptr %ptr)',
            'call void asm sideeffect ";", "r"(ptr %array)',
        )
        variants = [LLVM.replace('  ret float %out', f'  {call}\n  ret float %out') for call in before_rets]
        variants += [LLVM.replace(a, b) for a, b in (
            ('store float %val', 'store volatile float %val'),
            ('load float, ptr %array', 'load atomic float, ptr %array monotonic'),
            ('getelementptr inbounds', 'getelementptr'),
            ('i32 %lane', 'i32 2'),
            ('i32 16, i1 false', 'i32 8, i1 false'),
            ('i32 16, i1 false', 'i32 16, i1 true'),
            ('i32 %lane', 'i64 4294967296'),
            ('e-p:32:32', 'e-p:32:32:32:16'),
            ('n8:16:32:64', 'f32:64-n8:16:32:64'),
            ('spir-unknown-unknown', 'x86_64-unknown-linux-gnu'),
        )]
        for text in variants:
            with self.subTest(text=text):
                self.assertEqual(promote(text), (text, 0))

    def test_refuses_out_of_range_constant_alongside_dynamic_access(self):
        for i in (-1, 4):
            with self.subTest(index=i):
                text = LLVM.replace(
                    '  %old = load float, ptr %ptr, align 4',
                    f'  %bad = getelementptr inbounds [4 x float], ptr %array, i32 0, i32 {i}\n'
                    '  store float %inc, ptr %bad, align 4\n'
                    '  %old = load float, ptr %ptr, align 4',
                )
                self.assertEqual(promote(text), (text, 0))

    def test_aggregate_zero_and_lifetime_removal(self):
        memset = '  call void @llvm.memset.p0.i32(ptr align 4 %array, i8 0, i32 16, i1 false)'
        for ty in ('[4 x float]', '<4 x float>'):
            with self.subTest(ty=ty):
                text = LLVM.replace(memset, f'  call void @llvm.lifetime.start.p0(ptr %array)\n'
                                    f'  store {ty} zeroinitializer, ptr %array, align 4')
                text = text.replace('  ret float %out', '  call void @llvm.lifetime.end.p0(i64 16, ptr %array)\n  ret float %out')
                changed, count = promote(text)
                self.assertEqual(count, 1)
                self.assertNotIn('@llvm.lifetime.', changed)
                self.assertIn('store <4 x float> zeroinitializer, ptr %m2v.scratch.', changed)


def build_pair(work, src, entry=None):
    if entry is None:
        entry = re.search(r'\[\[kernel\]\] void (\w+)\(', src.read_text())[1]
    tool_names = (('CLANG', 'clang'), ('OPT', 'opt'), ('CLSPV', 'clspv'),
                  ('SPIRV_VAL', 'spirv-val'), ('SPIRV_DIS', 'spirv-dis'))
    programs = {k: harness.tool(k, v) for k, v in tool_names}
    ir, spv, asm = [], [], []
    for i in range(2):
        env = dict(os.environ, **programs, M2V_DEFS=FLAG if i else '', M2V_NATIVE_BUILTINS='none',
                   M2V_OPT='-O0 -Xclang -disable-O0-optnone')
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
        spv.append(json.loads(result.stdout.strip().splitlines()[-1])['spv'])
        subprocess.run([env['SPIRV_VAL'], '--target-env', 'vulkan1.3', spv[-1]], check=True, timeout=30)
        asm.append(subprocess.check_output([env['SPIRV_DIS'], '--no-color', spv[-1]], text=True, timeout=30))
    return ir, spv, asm


def report_counts(label, ir, asm):
    llvm = tuple(map(llvm_counts, ir))
    spv = tuple(map(private_counts, asm))
    total = tuple(sum(opcodes(x).values()) for x in asm)
    print(f'{label}: LLVM (allocas, loads, stores) {llvm[0]} -> {llvm[1]}; '
          f'SPIR-V Function (variables, loads, stores) {spv[0]} -> {spv[1]}; total {total[0]} -> {total[1]}', flush=True)
    return llvm, spv


class VulkanScratch(unittest.TestCase):
    def test_captured_bitlinear(self):
        with tempfile.TemporaryDirectory() as td:
            ir, _, asm = build_pair(Path(td), CAPTURE)
        (a, b), (c, d) = report_counts('Captured MLX BitLinear', ir, asm)
        self.assertGreater(a[0], b[0])
        self.assertGreater(a[1] + a[2], b[1] + b[2])
        self.assertLessEqual(d[1] + d[2], c[1] + c[2])

    def test_dynamic_tile_removes_function_storage_and_matches_bits(self):
        harness.tool('CC', 'cc')
        if not runner.LVP:
            if os.getenv('M2V_REQUIRE_E2E'):
                self.fail('lavapipe required (install mesa-vulkan-drivers)')
            self.skipTest('lavapipe ICD unavailable')
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            src = work / 'slots.metal'
            src.write_text(PROBE)
            ir, spv, asm = build_pair(work, src, 'slot_accumulate')
            (a, b), (c, d) = report_counts('Dynamic indexed accumulate', ir, asm)
            self.assertGreater(a[0], b[0])
            self.assertGreater(c[1] + c[2], 0)
            self.assertEqual(d, (0, 0, 0))
            self.assertRegex(asm[1], r'\bOpVector(?:Extract|Insert)Dynamic\b')
            local = 32
            rng = random.Random(150)
            inputs = [w for i in range(local) for w in (i, rng.randrange(2**32))]
            values = []
            for n, seed in zip(inputs[::2], inputs[1::2]):
                lanes = [0, 0, 0, 0]
                perm = seed & 3
                for i in range(n & 31):
                    lanes[(i * 3 + perm) & 3] += (i & 3) + 1
                values.append(float(sum(lanes[(perm + j) & 3] * w for j, w in enumerate((8192, 256, 16, 1)))))
            buf = work / 'io.bin'
            input_bits = struct.pack(f'<{len(inputs)}I', *inputs)
            buf.write_bytes(input_bits + bytes(local * 4))
            expected = input_bits + struct.pack(f'<{local}f', *values)
            exe = runner.build(td)
            self.assertIsNotNone(exe, 'could not build m2v-run')
            env = dict(os.environ, VK_ICD_FILENAMES=str(runner.LVP), M2V_DEV='0')
            for i, module in enumerate(spv):
                dest = work / f'arm{i}.bin'
                cmd = [str(exe), module, 'slot_accumulate', '1', '1', '1', '--local', str(local), '1', '1',
                       '--no-timestamps', '--buf', str(buf), '--dump', f'0:{dest}']
                run = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=60)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertTrue(dest.read_bytes() == expected, f'arm {i} changed byte output')


if __name__ == '__main__':
    unittest.main()
