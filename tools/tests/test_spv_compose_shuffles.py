"""Test late vector-shuffle composition and bit-exact packed tiling on Vulkan."""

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
from spv_compose_shuffles import SHUFFLE, TYPE_VECTOR, UNDEFINED, fold
from spv_coherent import MAGIC, instructions

FLAG = '-DM2V_COMPOSE_VECTOR_SHUFFLES'
U32, V2, V4, A, B, C, LO, HI, MID, OUT = range(100, 110)
LOCAL = 64


def fixture(body, annotations=()):
    words = [MAGIC, 0x10500, 0, 512, 0]
    records = ((21, U32, 32, 0), (TYPE_VECTOR, V2, U32, 2), (TYPE_VECTOR, V4, U32, 4),
               (1, V4, A), (1, V4, B), (1, V4, C), (248, 220))
    for op, *args in (*annotations, *records, *body):
        words.extend([((len(args) + 1) << 16) | op, *args])
    return struct.pack(f'<{len(words)}I', *words)


def decode(buf):
    return {p[1]: p for _, op, p in instructions(struct.unpack(f'<{len(buf) // 4}I', buf)) if op == SHUFFLE}


class Masks(unittest.TestCase):
    def test_both_intermediates_and_an_outer_rotation_fold(self):
        binary = fixture((
            (SHUFFLE, V4, LO, A, B, 0, 4, 1, 5),
            (SHUFFLE, V4, HI, A, B, 2, 6, 3, 7),
            (SHUFFLE, V4, MID, LO, HI, 0, 1, 6, 7),
            (SHUFFLE, V4, OUT, MID, MID, 1, 6, 3, 4),
        ))
        after, removed = fold(binary)
        self.assertEqual(removed, 3)
        self.assertEqual(decode(after), {OUT: (V4, OUT, B, A, 0, 7, 3, 4)})
        self.assertEqual(fold(after), (after, 0))

    def test_narrow_intermediate_and_preserved_outer_undef(self):
        binary = fixture((
            (SHUFFLE, V2, LO, A, B, 2, UNDEFINED),
            (SHUFFLE, V4, OUT, LO, B, 0, 3, UNDEFINED, 5),
        ))
        after, removed = fold(binary)
        self.assertEqual(removed, 1)
        self.assertEqual(decode(after)[OUT], (V4, OUT, A, B, 2, 5, UNDEFINED, 7))

    def test_refuses_three_sources_undefined_reads_and_live_intermediates(self):
        lo = (SHUFFLE, V4, LO, A, B, 0, 4, 1, 5)
        outer = (SHUFFLE, V4, OUT, LO, B, 0, 1, 6, 7)
        for body, decorations in (
            ((lo, (SHUFFLE, V4, OUT, LO, C, 0, 1, 6, 7)), ()),
            (((SHUFFLE, V4, LO, A, B, UNDEFINED, 4, 1, 5), outer), ()),
            ((lo, outer, (83, V4, MID, LO)), ()),  # OpCopyObject still needs LO
            ((lo, (248, 221), outer), ()),
            ((lo, outer), ((71, OUT, 0),)),
            ((lo, outer), ((74, 400, LO),)),  # an annotation referring to LO
        ):
            with self.subTest(body=body, decorations=decorations):
                original = fixture(body, annotations=decorations)
                self.assertEqual(fold(original), (original, 0))


# Interleave two packed KV vectors, select the pairs at opposite ends of
# a tile, then change lane order for the consumer. The FP16 bit patterns
# can include NaNs and signed zero: no floating arithmetic is involved.
SPVAS = '''\
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %buffer
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %rows ArrayStride 16
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %buffer DescriptorSet 0
OpDecorate %buffer Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%u3 = OpTypeVector %uint 3
%u4 = OpTypeVector %uint 4
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%dststart = OpConstant %uint 128
%rows = OpTypeRuntimeArray %u4
%block = OpTypeStruct %rows
%input_vec = OpTypePointer Input %u3
%sb = OpTypePointer StorageBuffer %block
%rowptr = OpTypePointer StorageBuffer %u4
%gid = OpVariable %input_vec Input
%buffer = OpVariable %sb StorageBuffer
%main = OpFunction %void None %fn
%entry = OpLabel
%grid = OpLoad %u3 %gid
%i = OpCompositeExtract %uint %grid 0
%in0 = OpIMul %uint %i %two
%in1 = OpIAdd %uint %in0 %one
%outidx = OpIAdd %uint %i %dststart
%ap = OpAccessChain %rowptr %buffer %zero %in0
%bp = OpAccessChain %rowptr %buffer %zero %in1
%outp = OpAccessChain %rowptr %buffer %zero %outidx
%a = OpLoad %u4 %ap
%b = OpLoad %u4 %bp
%lo = OpVectorShuffle %u4 %a %b 0 4 1 5
%hi = OpVectorShuffle %u4 %a %b 2 6 3 7
%ends = OpVectorShuffle %u4 %lo %hi 0 1 6 7
%result = OpVectorShuffle %u4 %ends %ends 1 6 3 4
OpStore %outp %result
OpReturn
OpFunctionEnd
'''

MSL = '''\
[[kernel]] void kv_braid(device uint4* rows [[buffer(0)]], uint3 tid [[thread_position_in_grid]]) {
    uint i = tid.x;
    uint4 a = rows[2u * i];
    uint4 b = rows[2u * i + 1u];
    uint4 lo = uint4(a.x, b.x, a.y, b.y);
    uint4 hi = uint4(a.z, b.z, a.w, b.w);
    uint4 ends = uint4(lo.x, lo.y, hi.z, hi.w);
    rows[128u + i] = uint4(ends.y, ends.z, ends.w, ends.x);
}
'''

LLVM = '''\
define <4 x i32> @braid(<4 x i32> %a, <4 x i32> %b) {
entry:
  %lo = shufflevector <4 x i32> %a, <4 x i32> %b, <4 x i32> <i32 0, i32 4, i32 1, i32 5>
  %hi = shufflevector <4 x i32> %a, <4 x i32> %b, <4 x i32> <i32 2, i32 6, i32 3, i32 7>
  %ends = shufflevector <4 x i32> %lo, <4 x i32> %hi, <4 x i32> <i32 0, i32 1, i32 6, i32 7>
  %rotate = shufflevector <4 x i32> %ends, <4 x i32> %ends, <4 x i32> <i32 1, i32 6, i32 3, i32 4>
  ret <4 x i32> %rotate
}
'''


def check_vulkan_pair(work):
    assembler = harness.tool('SPIRV_AS', 'spirv-as')
    validator = harness.tool('SPIRV_VAL', 'spirv-val')
    disassemble = harness.tool('SPIRV_DIS', 'spirv-dis')
    source = work / 'kv.spvasm'
    source.write_text(SPVAS)
    base, composed = work / 'baseline.spv', work / 'composed.spv'
    subprocess.run([assembler, '--target-env', 'vulkan1.3', str(source), '-o', str(base)], check=True, timeout=30)
    new, removed = fold(base.read_bytes())
    if removed != 3:
        raise AssertionError(f'expected three eliminated shuffles, removed {removed}')
    composed.write_bytes(new)
    counts = []
    for module in (base, composed):
        subprocess.run([validator, '--target-env', 'vulkan1.3', str(module)], check=True, timeout=30)
        counts.append(opcodes(subprocess.check_output([disassemble, str(module)], text=True, timeout=30)))
    return (base, composed), counts


class IndependentGate(unittest.TestCase):
    def test_verify_llvm_and_count_spirv_before_after(self):
        opt = harness.tool('OPT', 'opt')
        candidate_ir = LLVM  # the optimization is after LLVM and clspv
        ir_counts = []
        for ir in (LLVM, candidate_ir):
            subprocess.run([opt, '-passes=verify', '-disable-output', '-'], input=ir, text=True,
                           check=True, timeout=30)
            ir_counts.append(len(re.findall(r'= shufflevector\b', ir)))
        self.assertEqual(ir_counts, [4, 4])
        with tempfile.TemporaryDirectory() as td:
            _, (a, b) = check_vulkan_pair(Path(td))
        self.assertEqual([x['OpVectorShuffle'] for x in (a, b)], [4, 1])
        self.assertEqual(sum(a.values()) - sum(b.values()), 3)
        self.assertEqual((a['OpLoad'], a['OpStore']), (b['OpLoad'], b['OpStore']))
        print(f'Packed KV lane layout: LLVM shufflevector 4 -> 4; Vulkan OpVectorShuffle 4 -> 1; '
              f'total SPIR-V {sum(a.values())} -> {sum(b.values())}', flush=True)

    def test_vulkan_bit_parity_on_packed_tiles(self):
        harness.tool('CC', 'cc')
        if not runner.LVP:
            if os.environ.get('M2V_REQUIRE_E2E'):
                self.fail('lavapipe required (install mesa-vulkan-drivers)')
            self.skipTest('lavapipe ICD unavailable')
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            modules, _ = check_vulkan_pair(work)
            rng = random.Random(5122)
            words = [rng.getrandbits(32) for _ in range(LOCAL * 8)]
            words[:8] = [0x80000000, 0x7fc01234, 0x7e018000, 0x7f800000, 0xffffffff, 0x00007c00, 1, 0x7fc05678]
            initial = struct.pack(f'<{len(words)}I', *words)
            reference = [w for i in range(0, len(words), 8) for w in (words[i + 4], words[i + 3], words[i + 7], words[i])]
            expected = initial + struct.pack(f'<{len(reference)}I', *reference)
            buf = work / 'io.bin'
            buf.write_bytes(initial + bytes(len(reference) * 4))
            exe = runner.build(td)
            self.assertIsNotNone(exe, 'could not build m2v-run')
            env = dict(os.environ, VK_ICD_FILENAMES=str(runner.LVP), M2V_DEV='0')
            for i, spv in enumerate(modules):
                dest = work / f'arm{i}.bin'
                cmd = [str(exe), str(spv), 'main', '1', '1', '1', '--no-timestamps', '--buf', str(buf), '--dump', f'0:{dest}']
                run = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=60, check=False)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertTrue(dest.read_bytes() == expected, f'{spv.name} changed packed lane bits')


class ClspvPipeline(unittest.TestCase):
    def test_compile_opt_in_preserves_llvm_and_never_increases_shuffles(self):
        names = (('CLANG', 'clang'), ('OPT', 'opt'), ('CLSPV', 'clspv'),
                 ('SPIRV_VAL', 'spirv-val'), ('SPIRV_DIS', 'spirv-dis'))
        tools = {key: harness.tool(key, name) for key, name in names}
        ir, spirv = [], []
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            src = work / 'packed.metal'
            src.write_text(MSL)
            for i in range(2):
                env = dict(os.environ, **tools, M2V_DEFS=FLAG if i else '')
                ll = subprocess.check_output([sys.executable, '-c', LLVM_IR, str(ROOT / 'sweep'), str(src),
                                              str(work / f'ir{i}'), 'kv_braid'], env=env, text=True, timeout=180)
                subprocess.run([tools['OPT'], '-passes=verify', '-disable-output', '-'], input=ll,
                               text=True, check=True, timeout=30)
                ir.append(ll.splitlines()[2:])
                p = subprocess.run([sys.executable, str(ROOT / 'tools/m2v-compile'), '--msl', str(src),
                                    '--out', str(work / f'out{i}'), '--cache', str(work / 'cache'), '--json'],
                                   env=env, text=True, capture_output=True, timeout=180, check=False)
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                module = json.loads(p.stdout.strip().splitlines()[-1])['spv']
                subprocess.run([tools['SPIRV_VAL'], '--target-env', 'vulkan1.3', module], check=True, timeout=30)
                spirv.append(opcodes(subprocess.check_output([tools['SPIRV_DIS'], module], text=True, timeout=30)))
        self.assertEqual(*ir)
        # LLVM may already have composed some or all of these source-level
        # shuffles. The independent gate pins the actual late-stage savings.
        a, b = spirv
        self.assertLessEqual(b['OpVectorShuffle'], a['OpVectorShuffle'])
        self.assertEqual((a['OpLoad'], a['OpStore']), (b['OpLoad'], b['OpStore']))
        print(f'Production clspv opt-in: {a["OpVectorShuffle"]} -> {b["OpVectorShuffle"]} SPIR-V shuffles', flush=True)


if __name__ == '__main__':
    unittest.main()
