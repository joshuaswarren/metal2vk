#!/usr/bin/env python3
"""Matched Vulkan timing for batch/head/token address math from TurboQuant.

The table makes the reconstructed index a real buffer address; keeping the
batch/head row live models kernels that also index a separate query tensor.
This fixture measures the address math, not end-to-end attention throughput.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
from statistics import median
import struct
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'sweep'))
from spv_coherent import instructions  # noqa: E402
from spv_radix import fold  # noqa: E402

LOCAL, STEPS, STEP, MASK = 64, 64, 1664525, 0xffffffff


def assembly(keep_row=False):
    return f'''OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %in %table %out
OpExecutionMode %main LocalSize {LOCAL} 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %arr ArrayStride 4
OpMemberDecorate %buf 0 Offset 0
OpDecorate %buf Block
OpDecorate %in DescriptorSet 0
OpDecorate %in Binding 0
OpDecorate %table DescriptorSet 0
OpDecorate %table Binding 1
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 2
%void = OpTypeVoid
%bool = OpTypeBool
%u = OpTypeInt 32 0
%v3 = OpTypeVector %u 3
%arr = OpTypeRuntimeArray %u
%buf = OpTypeStruct %arr
%bptr = OpTypePointer StorageBuffer %buf
%uptr = OpTypePointer StorageBuffer %u
%gptr = OpTypePointer Input %v3
%fn = OpTypeFunction %void
%gid = OpVariable %gptr Input
%in = OpVariable %bptr StorageBuffer
%table = OpVariable %bptr StorageBuffer
%out = OpVariable %bptr StorageBuffer
%zero = OpConstant %u 0
%one = OpConstant %u 1
%two = OpConstant %u 2
%three = OpConstant %u 3
%rounds = OpConstant %u {STEPS}
%step = OpConstant %u {STEP}
%tablemask = OpConstant %u 255
%main = OpFunction %void None %fn
%entry = OpLabel
%gvec = OpLoad %v3 %gid
%x = OpCompositeExtract %u %gvec 0
%ip = OpIMul %u %x %three
%ip1 = OpIAdd %u %ip %one
%ip2 = OpIAdd %u %ip %two
%idxp = OpAccessChain %uptr %in %zero %ip
%hp = OpAccessChain %uptr %in %zero %ip1
%tp = OpAccessChain %uptr %in %zero %ip2
%initial = OpLoad %u %idxp
%H = OpLoad %u %hp
%T = OpLoad %u %tp
%HT = OpIMul %u %H %T
OpBranch %loop
%loop = OpLabel
%iter = OpPhi %u %zero %entry %inext %continue
%n = OpPhi %u %initial %entry %nnext %continue
%acc = OpPhi %u %zero %entry %anext %continue
%cond = OpULessThan %bool %iter %rounds
OpLoopMerge %done %continue None
OpBranchConditional %cond %work %done
%work = OpLabel
%b = OpUDiv %u %n %HT
%rem = OpUMod %u %n %HT
%h = OpUDiv %u %rem %T
%t = OpUMod %u %rem %T
%bh = OpIMul %u %b %H
%row = OpIAdd %u %bh %h
%offset = OpIMul %u %row %T
%flat = OpIAdd %u %offset %t
%slot = OpBitwiseAnd %u %flat %tablemask
%ptr = OpAccessChain %uptr %table %zero %slot
%v = OpLoad %u %ptr
%contrib = {'OpBitwiseXor %u %v %row' if keep_row else 'OpCopyObject %u %v'}
OpBranch %continue
%continue = OpLabel
%anext = OpIAdd %u %acc %contrib
%nnext = OpIAdd %u %n %step
%inext = OpIAdd %u %iter %one
OpBranch %loop
%done = OpLabel
%op = OpAccessChain %uptr %out %zero %x
OpStore %op %acc
OpReturn
OpFunctionEnd
'''


def counts(data):
    ops = Counter()
    active = False
    for _, op, _ in instructions(struct.unpack(f'<{len(data) // 4}I', data)):
        if op == 54:
            active = True
        if active:
            ops[op] += 1
        if op == 56:
            active = False
    return {'function_ops': sum(ops.values()), 'udiv': ops[134], 'umod': ops[137],
            'sha256': sha256(data).hexdigest()}


def pack(values):
    return struct.pack(f'<{len(values)}I', *values)


def make_inputs(size, keep_row):
    rng = Random(209)
    table = [rng.getrandbits(32) for _ in range(256)]
    dims = [(1, 1), (8, 32), (13, 511), (32, 8191), (65539, 65538)]
    triples, expected = [], []
    for i in range(size):
        h, t = dims[(i // LOCAL) % len(dims)]
        n = [0, MASK, (h * t - 1) & MASK, rng.getrandbits(32)][i % 4]
        triples.extend((n, h, t))
        acc = 0
        for _ in range(STEPS):
            # Flat indexing needs no division. The separately live row uses
            # Python integers with the original unsigned 32-bit stride wrap.
            row = 0
            if keep_row:
                b, rem = divmod(n, (h * t) & MASK)
                row = (b * h + rem // t) & MASK
            acc = (acc + (table[n & 255] ^ row)) & MASK
            n = (n + STEP) & MASK
        expected.append(acc)
    return pack(triples), pack(table), pack(expected)


def bench(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    a, b = (out / f'{arm}.spv' for arm in ('before', 'after'))
    source = a.with_suffix('.spvasm')
    source.write_text(assembly(args.keep_row), encoding='utf-8')
    subprocess.run(['spirv-as', '--target-env', 'vulkan1.3', source, '-o', a], check=True)
    original = a.read_bytes()
    candidate, folds, removed = fold(original)
    b.write_bytes(candidate)
    before, after = map(counts, (original, candidate))
    expected_ops = (2, 1, 2) if args.keep_row else (0, 0, 8)
    if (folds, after['udiv'], after['umod'], removed) != (1, *expected_ops):
        raise RuntimeError(f'unexpected rewrite: {folds=} {removed=} {before=} {after=}')
    if before['function_ops'] - after['function_ops'] != removed:
        raise RuntimeError(f'unexpected function instruction change: {before=} {after=}')
    for path in (a, b):
        subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', path], check=True)
    subprocess.run(['spirv-dis', b, '-o', b.with_suffix('.spvasm')], check=True)

    lanes = args.groups * LOCAL
    inp, table, blank, dump = (out / name for name in ('in.bin', 'table.bin', 'blank.bin', 'output.bin'))
    inputs, table_bytes, expected = make_inputs(lanes, args.keep_row)
    inp.write_bytes(inputs)
    table.write_bytes(table_bytes)
    blank.write_bytes(bytes(len(expected)))
    device = None

    def run(spv):
        nonlocal device
        cmd = [args.runner.resolve(), spv, 'main', str(args.groups), '1', '1', '--iters', str(args.iters),
               '--warmup', '2', '--buf', inp, '--buf', table, '--buf', blank, '--dump', f'2:{dump}']
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if p.returncode:
            raise RuntimeError(p.stderr + p.stdout)
        result = json.loads(p.stdout.strip().splitlines()[-1])
        if dump.read_bytes() != expected:
            raise RuntimeError(f'{spv.name} differs from the independent uint32 oracle')
        if device is not None and result['device'] != device:
            raise RuntimeError('Vulkan device changed during benchmark')
        device = result['device']
        timing = result['timing']
        if not timing['timestamps'] or not timing['gpu_us']:
            raise RuntimeError('Vulkan timestamps unavailable')
        return timing

    rounds = [[run(spv) for spv in (a, b, b, a)] for _ in range(args.cycles)]
    speeds = [(r[0]['gpu_us'] + r[3]['gpu_us']) / (r[1]['gpu_us'] + r[2]['gpu_us']) for r in rounds]
    report = {'scope': 'synthetic TurboQuant address math, not model throughput', 'device': device,
              'groups': args.groups, 'local_size': LOCAL, 'steps': STEPS, 'keep_row': args.keep_row,
              'cpu_affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
              'lp_num_threads': os.environ.get('LP_NUM_THREADS'), 'order': 'ABBA', 'before': before, 'after': after,
              'checked_u32_per_leg': lanes, 'oracle_sha256': sha256(expected).hexdigest(), 'rounds': rounds,
              'paired_speedups': speeds, 'paired_median_speedup': median(speeds)}
    (out / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f"Function ops {before['function_ops']} → {after['function_ops']}; "
          f"UDiv {before['udiv']} → {after['udiv']}; UMod {before['umod']} → {after['umod']}; "
          f'{lanes} lanes bit-exact; {median(speeds):.3f}× paired median ({sum(s > 1 for s in speeds)}/{len(speeds)})')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runner', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--groups', type=int, default=128)
    p.add_argument('--iters', type=int, default=48)
    p.add_argument('--cycles', type=int, default=9)
    p.add_argument('--keep-row', action='store_true')
    bench(p.parse_args())


if __name__ == '__main__':
    main()
