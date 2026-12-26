#!/usr/bin/env python3
"""Matched Vulkan timings for Metal's integer subgroup product algorithms.

The stand-alone GLSL fixture translates the shim's full-lane and sparse-lane
algorithms literally. It can run without clspv. A separate test checks the real
Metal-to-SPIR-V producer. Results are not end-to-end model throughput.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import re
from statistics import median
import struct
import subprocess

LOCAL = 64
MASK = 0xffffffff

SOURCE = '''#version 450
#extension GL_KHR_shader_subgroup_basic : require
#ifdef NATIVE
#extension GL_KHR_shader_subgroup_arithmetic : require
#else
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
#endif
layout(local_size_x = 64) in;
layout(set=0, binding=0, std430) readonly buffer Input { uvec2 row[]; } src;
layout(set=0, binding=1, std430) writeonly buffer Output { uint word[]; } dst;
#ifndef NATIVE
bool running(uvec4 run, uint l) { return ((run[l >> 5] >> (l & 31u)) & 1u) != 0u; }
bool full(uvec4 run) { return uint(bitCount(run.x) + bitCount(run.y)) == gl_SubgroupSize; }
uint product(uint x) {
    uvec4 run = subgroupBallot(true);
    uint r = 1u;
    if (full(run)) {
        r = x;
        for (uint o = gl_SubgroupSize >> 1; o != 0u; o >>= 1) r *= subgroupShuffleXor(r, o);
    } else {
        for (uint i = 0u; i < gl_SubgroupSize; ++i)
            if (running(run, i)) r *= subgroupShuffle(x, i);
    }
    return r;
}
uint prefix(uint x, bool own) {
    uvec4 run = subgroupBallot(true);
    uint l = gl_SubgroupInvocationID;
    uint r = 1u;
    if (full(run)) {
        for (uint o = 1u; o < gl_SubgroupSize; o <<= 1) {
            uint y = subgroupShuffle(x, l >= o ? l - o : l);
            if (l >= o) x *= y;
        }
        if (own) return x;
        uint y = subgroupShuffle(x, l != 0u ? l - 1u : l);
        return l != 0u ? y : 1u;
    }
    for (uint i = 0u; i < gl_SubgroupSize; ++i) {
        if (running(run, i)) {
            uint y = subgroupShuffle(x, i);
            if (own ? i <= l : i < l) r *= y;
        }
    }
    return r;
}
#endif
void main() {
    uint idx = gl_GlobalInvocationID.x;
    uvec2 data = src.row[idx];
    uint bits = data.x;
    uint p = 0u, inc = 0u, exc = 0u;
    if (data.y != 0u) {
        for (uint i = 0u; i < SITES; ++i) {
#ifdef NATIVE
            p += subgroupMul(bits);
            inc += subgroupInclusiveMul(bits);
            exc += subgroupExclusiveMul(bits);
#else
            p += product(bits);
            inc += prefix(bits, true);
            exc += prefix(bits, false);
#endif
            bits = bits * 1664525u + 2u;
        }
    }
    dst.word[5u * idx] = gl_SubgroupID;
    dst.word[5u * idx + 1u] = gl_SubgroupInvocationID;
    dst.word[5u * idx + 2u] = p;
    dst.word[5u * idx + 3u] = inc;
    dst.word[5u * idx + 4u] = exc;
}
'''


def compile_shaders(out, sites):
    src = out / 'product.comp'
    src.write_text(SOURCE, encoding='utf-8')
    result = {}
    for arm in ('before', 'after'):
        raw, spv, text = [out / f'{arm}.{suffix}' for suffix in ('raw.spv', 'spv', 'spvasm')]
        defs = ['-DNATIVE=1'] if arm == 'after' else []
        subprocess.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', f'-DSITES={sites}u',
                        *defs, '-o', raw, src], capture_output=True, check=True, timeout=30)
        subprocess.run(['spirv-opt', '--target-env=vulkan1.3', '-O', raw, '-o', spv], check=True, timeout=30)
        subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', spv], check=True, timeout=30)
        subprocess.run(['spirv-dis', spv, '-o', text], check=True, timeout=30)
        code = text.read_text(encoding='utf-8').split(' = OpFunction ', 1)[1]
        ops = Counter(re.findall(r'^\s*(?:%\S+ = )?(Op\w+)\b', code, re.MULTILINE))
        result[arm] = {'function_ops': ops.total() + 1, 'imul_collectives': ops['OpGroupNonUniformIMul'],
                       'ballots': ops['OpGroupNonUniformBallot'],
                       'shuffles': ops['OpGroupNonUniformShuffle'] + ops['OpGroupNonUniformShuffleXor'],
                       'sha256': sha256(spv.read_bytes()).hexdigest()}
    if result['before']['imul_collectives'] or result['after']['imul_collectives'] != 3:
        raise RuntimeError(f'unexpected native opcode shape: {result}')
    if result['after']['shuffles'] or result['after']['ballots']:
        raise RuntimeError(f'native arm retains software collective operations: {result}')
    return result


def check_output(data, values, sites):
    got = list(struct.iter_unpack('<5I', data))
    if len(got) != len(values):
        raise RuntimeError('incorrect result buffer length')
    subgroups = {}
    for i, (sg, lane, _, _, _) in enumerate(got):
        lanes = subgroups.setdefault((i // LOCAL, sg), {})
        if lane in lanes:
            raise RuntimeError('duplicate lane ID in a subgroup')
        lanes[lane] = i
    for lanes in subgroups.values():
        active = [i for _, i in sorted(lanes.items()) if values[i][1]]
        factors = {i: values[i][0] for i in active}
        expected = {i: [0, 0, 0] for i in lanes.values()}
        for _ in range(sites):
            acc = 1
            for i in active:
                expected[i][2] = (expected[i][2] + acc) & MASK
                acc = (acc * factors[i]) & MASK
                expected[i][1] = (expected[i][1] + acc) & MASK
                factors[i] = (factors[i] * 1664525 + 2) & MASK
            for i in active:
                expected[i][0] = (expected[i][0] + acc) & MASK
        for i, want in expected.items():
            if tuple(want) != got[i][2:]:
                raise RuntimeError(f'invocation {i}: {got[i][2:]} != {want}')


def bench(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    counts = compile_shaders(out, args.sites)
    rng = Random(628)
    n = args.groups * LOCAL
    values = [(0 if i % 29 == 0 else MASK if i % 13 == 0 else rng.getrandbits(32) | 1,
               int(not args.sparse or (i % 7 in (1, 3, 4, 6) and i // LOCAL % 11 != 0))) for i in range(n)]
    inp, blank, dump = (out / f'{name}.bin' for name in ('input', 'blank', 'actual'))
    inp.write_bytes(b''.join(struct.pack('<II', *pair) for pair in values))
    blank.write_bytes(bytes(n * 20))
    device = None
    output_hash = None

    def run(arm):
        nonlocal device, output_hash
        cmd = [args.runner.resolve(), out / f'{arm}.spv', 'main', str(args.groups), '1', '1',
               '--iters', str(args.iters), '--warmup', '2', '--buf', inp, '--buf', blank, '--dump', f'1:{dump}']
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
        if p.returncode:
            raise RuntimeError(p.stderr + p.stdout)
        result = json.loads(p.stdout.strip().splitlines()[-1])
        data = dump.read_bytes()
        digest = sha256(data).hexdigest()
        if device is None:
            device, output_hash = result['device'], digest
            check_output(data, values, args.sites)
        elif device != result['device'] or output_hash != digest:
            # Check each implementation against the independent oracle even if
            # a driver chooses a different legal mapping of lanes to indices.
            check_output(data, values, args.sites)
            raise RuntimeError('device or subgroup mapping/output changed across ABBA arms')
        timing = result['timing']
        if not timing['timestamps'] or not timing['gpu_us']:
            raise RuntimeError('Vulkan timestamps unavailable')
        return timing

    rounds = [[run(arm) for arm in ('before', 'after', 'after', 'before')] for _ in range(args.cycles)]
    speeds = [(r[0]['gpu_us'] + r[3]['gpu_us']) / (r[1]['gpu_us'] + r[2]['gpu_us']) for r in rounds]
    report = {'scope': 'synthetic subgroup integer products; device timings, not model throughput',
              'device': device, 'groups': args.groups, 'local_size': LOCAL, 'sites': args.sites,
              'cpu_affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
              'lp_num_threads': os.environ.get('LP_NUM_THREADS'), 'sparse': args.sparse, 'order': 'ABBA',
              'counts': counts, 'checked_lanes_per_arm': n, 'output_sha256': output_hash,
              'paired_speedups': speeds, 'paired_median_speedup': median(speeds), 'rounds': rounds}
    (out / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f"Function ops {counts['before']['function_ops']} → {counts['after']['function_ops']}; "
          f'{n} lanes bit-exact; {median(speeds):.3f}× paired median ({sum(s > 1 for s in speeds)}/{len(speeds)})')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runner', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--groups', type=int, default=96)
    p.add_argument('--sites', type=int, default=32)
    p.add_argument('--iters', type=int, default=24)
    p.add_argument('--cycles', type=int, default=9)
    p.add_argument('--sparse', action='store_true')
    bench(p.parse_args())


if __name__ == '__main__':
    main()
