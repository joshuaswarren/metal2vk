"""Packed INT4 extraction: SPIR-V rewrites, MLX compiler counts, and Vulkan parity."""
import json
import os
import random
import statistics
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
QMV = ROOT / "sweep/mlx-batch/vlmb/quantized_verify_affine_qmv_b4_gs64_t2_k512_n64_fp16.metal"
QMV_ENTRY = "custom_kernel_" + QMV.stem + "__float16_t_2_512_64_float16_t_uint32_t_float16_t_float16_t_float16_t"
sys.path.insert(0, str(ROOT / "sweep"))
import spv_bitfields as bfe


# Use IDs above fixture literals to test true single-use results separately
# from the binary pass's intentional raw-word collision false positives.
U32, I32, VEC, BASE, C0, C4, C8, C12, C15, C28, C_HOLES = range(100, 111)
INNER, RESULT, OTHER, SIGNED_BASE = range(200, 204)


def module(body, annotations=()):
    words = [bfe.MAGIC, 0x10500, 0, 300, 0]
    declaration = [(bfe.OP_TYPE_INT, U32, 32, 0), (bfe.OP_TYPE_INT, I32, 32, 1), (23, VEC, U32, 2)]
    declaration += [(bfe.OP_CONSTANT, U32, c, k) for c, k in zip(
        (C0, C4, C8, C12, C15, C28, C_HOLES), (0, 4, 8, 12, 15, 28, 0x50))]
    declaration += [(50, U32, 211, 8), (bfe.OP_FUNCTION, 290, 291, 0, 292), (bfe.OP_LABEL, 293),
                    (61, U32, BASE, 294), (61, I32, SIGNED_BASE, 295)]
    for op, *args in (*annotations, *declaration, *body):
        words.extend([((len(args) + 1) << 16) | op, *args])
    return struct.pack(f"<{len(words)}I", *words)


def decode(data):
    words = struct.unpack(f"<{len(data) // 4}I", data)
    return [(op, tuple(args)) for _, op, args in bfe.instructions(words)]


class Rewrite(unittest.TestCase):
    def test_unsigned_after_shift_in_either_order_and_arithmetic_shift(self):
        for shift in (bfe.SHR, bfe.ASHR):
            for operands in ((INNER, C15), (C15, INNER)):
                with self.subTest(shift=shift, operands=operands):
                    self.assert_pair([(shift, U32, INNER, BASE, C8), (bfe.AND, U32, RESULT, *operands)],
                                     bfe.BFE_U, U32, 8, 4)

    def test_reversed_unsigned_extract_ignores_masked_out_low_bits(self):
        # (x & 15) >> 3; the lower three 1 bits disappear.
        self.assert_pair([(bfe.OP_CONSTANT, U32, 210, 3), (bfe.AND, U32, INNER, C15, BASE),
                          (bfe.SHR, U32, RESULT, INNER, 210)], bfe.BFE_U, U32, 3, 1)

    def test_signed_extract_at_zero_and_nonzero_offset(self):
        for left in (C28, C12):
            with self.subTest(left=left):
                self.assert_pair([(bfe.SHL, I32, INNER, SIGNED_BASE, left), (bfe.ASHR, I32, RESULT, INNER, C28)],
                                 bfe.BFE_S, I32, 0 if left == C28 else 16, 4)

    def test_ineligible_pairs_leave_binary_identical(self):
        shift = (bfe.SHR, U32, INNER, BASE, C8)
        mask = (bfe.AND, U32, RESULT, INNER, C15)
        for body in (
            [shift, mask, (bfe.SHL, U32, OTHER, INNER, C4)],
            [shift, (bfe.OP_LABEL, 314), mask],
            [(bfe.SHR, U32, INNER, BASE, 211), mask],  # OpSpecConstant
            [(bfe.SHR, U32, INNER, BASE, C0), mask],
            [shift, (bfe.AND, U32, RESULT, INNER, C_HOLES)],
            [(bfe.SHR, U32, INNER, SIGNED_BASE, C8), mask],  # legal shift, but not a legal extract
            [(bfe.SHL, U32, INNER, BASE, C12), (bfe.ASHR, U32, RESULT, INNER, C8)],
            [(bfe.SHR, VEC, INNER, BASE, C8), (bfe.AND, VEC, RESULT, INNER, C15)],
            [(bfe.ASHR, U32, INNER, BASE, C28), (bfe.AND, U32, RESULT, INNER, C_HOLES)],
            [(bfe.ASHR, U32, INNER, BASE, C28), (bfe.AND, U32, RESULT, INNER, 210),
             (bfe.OP_CONSTANT, U32, 210, 31)],  # mask includes one bit of sign fill
        ):
            with self.subTest(body=body):
                original = module(body)
                self.assertEqual(bfe.fold(original), (original, 0))
        for target in (INNER, RESULT):
            original = module([shift, mask], [(bfe.OP_DECORATE, target, 0)])
            self.assertEqual(bfe.fold(original), (original, 0))

    def test_new_constants_are_shared_and_inside_module_bound(self):
        original = module([
            (bfe.SHL, I32, INNER, SIGNED_BASE, C12), (bfe.ASHR, I32, RESULT, INNER, C28),
            (bfe.SHL, I32, 204, SIGNED_BASE, C12), (bfe.ASHR, I32, OTHER, 204, C28),
        ])
        optimized, count = bfe.fold(original)
        self.assertEqual(count, 2)
        self.assertEqual(struct.unpack_from("<I", optimized, 12)[0], 302)
        code = decode(optimized)
        fn = next(i for i, (op, _) in enumerate(code) if op == bfe.OP_FUNCTION)
        self.assertEqual(code[fn - 2:fn], [(bfe.OP_CONSTANT, (I32, 300, 16)), (bfe.OP_CONSTANT, (I32, 301, 4))])
        self.assertIn((bfe.BFE_S, (I32, RESULT, SIGNED_BASE, 300, 301)), code)
        self.assertIn((bfe.BFE_S, (I32, OTHER, SIGNED_BASE, 300, 301)), code)
        self.assertEqual(bfe.fold(optimized), (optimized, 0))

    def assert_pair(self, body, opcode, ty, offset, width):
        original = module(body)
        optimized, count = bfe.fold(original)
        if opcode is None:
            self.assertEqual((optimized, count), (original, 0))
            return
        self.assertEqual(count, 1)
        code = decode(optimized)
        constants = {ident: (kind, val) for kind, ident, val in
                     (args for op, args in code if op == bfe.OP_CONSTANT)}
        [(kind, result, base, pos, nbits)] = [args for op, args in code if op == opcode]
        self.assertEqual((kind, result, base), (ty, RESULT, SIGNED_BASE if ty == I32 else BASE))
        self.assertEqual((constants[pos], constants[nbits]), ((ty, offset), (ty, width)))
        self.assertFalse(any(INNER in args for _, args in code))


# A fixed compute shader exercising signed and unsigned fields used by packed
# dequantization. Each dispatch reads the same immutable input; outputs are
# disjoint from the input and from other invocations, including in timing arms.
LOCAL, GROUPS = 64, 16
ITEMS = LOCAL * GROUPS
FIELDS = [(False, offset) for offset in range(4, 32, 4)] + [(True, offset) for offset in range(0, 28, 4)]


def packed_shader():
    lines = [
        'OpCapability Shader', 'OpMemoryModel Logical GLSL450',
        'OpEntryPoint GLCompute %main "main" %gid %ssbo', f'OpExecutionMode %main LocalSize {LOCAL} 1 1',
        'OpDecorate %gid BuiltIn GlobalInvocationId', 'OpDecorate %arr ArrayStride 4',
        'OpDecorate %block Block', 'OpMemberDecorate %block 0 Offset 0',
        'OpDecorate %ssbo DescriptorSet 0', 'OpDecorate %ssbo Binding 0',
        '%void = OpTypeVoid', '%fn = OpTypeFunction %void', '%uint = OpTypeInt 32 0',
        '%u3 = OpTypeVector %uint 3', '%arr = OpTypeRuntimeArray %uint', '%block = OpTypeStruct %arr',
        '%invec = OpTypePointer Input %u3', '%storage = OpTypePointer StorageBuffer %block',
        '%ptr = OpTypePointer StorageBuffer %uint', '%gid = OpVariable %invec Input',
        '%ssbo = OpVariable %storage StorageBuffer',
    ]
    lines += [f'%c{n} = OpConstant %uint {n}' for n in sorted(set(range(len(FIELDS))) |
              set(range(4, 32, 4)) | {15, ITEMS, len(FIELDS)})]
    lines += [
        '%main = OpFunction %void None %fn', '%entry = OpLabel', '%grid = OpLoad %u3 %gid',
        '%i = OpCompositeExtract %uint %grid 0', '%in = OpAccessChain %ptr %ssbo %c0 %i',
        '%w = OpLoad %uint %in', f'%row = OpIMul %uint %i %c{len(FIELDS)}',
        f'%out = OpIAdd %uint %row %c{ITEMS}',
    ]
    for j, (signed, offset) in enumerate(FIELDS):
        if signed:
            lines += [f'%left{j} = OpShiftLeftLogical %uint %w %c{28 - offset}',
                      f'%v{j} = OpShiftRightArithmetic %uint %left{j} %c28']
        else:
            lines += [f'%right{j} = OpShiftRightLogical %uint %w %c{offset}',
                      f'%v{j} = OpBitwiseAnd %uint %right{j} %c15']
        lines += [f'%j{j} = OpIAdd %uint %out %c{j}', f'%p{j} = OpAccessChain %ptr %ssbo %c0 %j{j}',
                  f'OpStore %p{j} %v{j}']
    return '\n'.join(lines + ['OpReturn', 'OpFunctionEnd', ''])


class Compiler(unittest.TestCase):
    def test_captured_mlx_q4_gemv_llvm_verifier_and_spirv_counts(self):
        programs = {name: harness.tool(name, default) for name, default in (
            ('CLANG', 'clang'), ('OPT', 'opt'), ('CLSPV', 'clspv'),
            ('SPIRV_DIS', 'spirv-dis'), ('SPIRV_VAL', 'spirv-val'))}
        old_env = dict(os.environ, **programs, M2V_DEFS='')
        new_env = dict(old_env, M2V_DEFS='-DM2V_BITFIELD_EXTRACT')
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            ir = [subprocess.check_output([sys.executable, '-c', LLVM_IR, str(ROOT / 'sweep'), str(QMV),
                                           str(work / str(i)), QMV_ENTRY], env=env, timeout=180)
                  for i, env in enumerate((old_env, new_env))]
            for ll in ir:
                subprocess.run([programs['OPT'], '-passes=verify', '-disable-output', '-'], input=ll, check=True, timeout=30)
            # The opt-in is deliberately a SPIR-V post-pass: LLVM instruction
            # counts must not change (only its generated file names can vary).
            self.assertEqual(ir[0].splitlines()[2:], ir[1].splitlines()[2:])
            asm = []
            for i, env in enumerate((old_env, new_env)):
                status = subprocess.check_output([
                    sys.executable, str(ROOT / 'tools/m2v-compile'), '--msl', str(QMV), '--name', QMV_ENTRY,
                    '--out', str(work / f'out{i}'), '--cache', str(work / 'cache'), '--json', '--timeout', '180',
                ], env=env, text=True, timeout=240)
                spv = json.loads(status.strip().splitlines()[-1])['spv']
                subprocess.run([programs['SPIRV_VAL'], '--target-env', 'vulkan1.3', spv], check=True, timeout=30)
                asm.append(subprocess.check_output([programs['SPIRV_DIS'], '--no-color', spv], text=True, timeout=30))
        old, new = map(opcodes, asm)
        count = new['OpBitFieldUExtract'] - old['OpBitFieldUExtract']
        self.assertGreater(count, 0)
        self.assertEqual(old['OpBitwiseAnd'] - new['OpBitwiseAnd'], count)
        self.assertEqual(old['OpShiftRightLogical'] + old['OpShiftRightArithmetic'] -
                         new['OpShiftRightLogical'] - new['OpShiftRightArithmetic'], count)
        for op in ('OpLoad', 'OpStore', 'OpFMul', 'OpFAdd'):
            self.assertEqual(old[op], new[op], op)
        self.assertLess(sum(new.values()), sum(old.values()))
        print(f'Captured MLX Q4 GEMV: {count * 2} -> {count} packed decode instructions; '
              f'{sum(old.values())} -> {sum(new.values())} total SPIR-V instructions', flush=True)

    def assemble_int4_pair(self, work):
        assembler = harness.tool('SPIRV_AS', 'spirv-as')
        validator = harness.tool('SPIRV_VAL', 'spirv-val')
        src = work / 'packed.spvasm'
        src.write_text(packed_shader())
        baseline, fused = work / 'baseline.spv', work / 'fused.spv'
        subprocess.run([assembler, '--target-env', 'vulkan1.3', str(src), '-o', str(baseline)], check=True, timeout=30)
        binary, n = bfe.fold(baseline.read_bytes())
        fused.write_bytes(binary)
        self.assertEqual(n, len(FIELDS))
        for spv in (baseline, fused):
            subprocess.run([validator, '--target-env', 'vulkan1.3', str(spv)], check=True, timeout=30)
        return baseline, fused

    def test_spirv_counts_on_int4_fixture(self):
        disassemble = harness.tool('SPIRV_DIS', 'spirv-dis')
        with tempfile.TemporaryDirectory() as td:
            before, after = [opcodes(subprocess.check_output([disassemble, str(spv)], text=True, timeout=30))
                             for spv in self.assemble_int4_pair(Path(td))]
        n = len(FIELDS)
        original_ops = ('OpShiftRightLogical', 'OpBitwiseAnd', 'OpShiftLeftLogical', 'OpShiftRightArithmetic')
        self.assertEqual(sum(before[op] for op in original_ops), 2 * n)
        self.assertEqual(sum(after[op] for op in original_ops), 0)
        self.assertEqual((after['OpBitFieldUExtract'], after['OpBitFieldSExtract']), (7, 7))
        self.assertEqual(sum(before.values()) - sum(after.values()), n)
        print(f'Packed INT4 fixture: {2 * n} -> {n} packed decode instructions; '
              f'{sum(before.values())} -> {sum(after.values())} total SPIR-V instructions', flush=True)

    def test_int4_vulkan_bit_parity_abba(self):
        harness.tool('CC', 'cc')
        if not runner.LVP:
            if os.environ.get('M2V_REQUIRE_E2E'):
                self.fail('lavapipe ICD required (install mesa-vulkan-drivers)')
            self.skipTest('lavapipe ICD not installed')
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            baseline, fused = self.assemble_int4_pair(work)
            rng = random.Random(491)
            data = [digit * 0x11111111 for digit in range(16)] + [0x76543210, 0xfedcba98]
            data += [rng.getrandbits(32) for _ in range(ITEMS - len(data))]
            source = work / 'input.bin'
            source.write_bytes(struct.pack(f'<{ITEMS}I', *data) + bytes(ITEMS * len(FIELDS) * 4))
            expected = data.copy()
            for word in data:
                for signed, offset in FIELDS:
                    value = (word >> offset) & 15
                    expected.append(value | 0xfffffff0 if signed and value >= 8 else value)
            reference = struct.pack(f'<{len(expected)}I', *expected)
            exe = runner.build(td)
            self.assertIsNotNone(exe, 'could not build m2v-run')
            env = dict(os.environ, VK_ICD_FILENAMES=str(runner.LVP), M2V_DEV='0')
            arm_us = {baseline: [], fused: []}
            for i, spv in enumerate((baseline, fused, fused, baseline)):
                dest = work / f'output{i}.bin'
                run = subprocess.run([str(exe), str(spv), 'main', str(GROUPS), '1', '1', '--warmup', '2', '--iters', '24',
                                      '--buf', str(source), '--dump', f'0:{dest}'], env=env, text=True,
                                     capture_output=True, timeout=60, check=False)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertTrue(dest.read_bytes() == reference, f'{spv.name} disagrees with INT4 oracle')
                timing = json.loads(run.stdout.strip().splitlines()[-1])['timing']
                arm_us[spv].append(timing['gpu_us'] / timing['iters'])
            print('Lavapipe advisory ABBA, us/dispatch (not a hardware speedup gate): '
                  f'baseline={statistics.median(arm_us[baseline]):.3f} {arm_us[baseline]}, '
                  f'fused={statistics.median(arm_us[fused]):.3f} {arm_us[fused]}', flush=True)


if __name__ == '__main__':
    unittest.main()
