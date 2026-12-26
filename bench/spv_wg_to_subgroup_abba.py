#!/usr/bin/env python3
"""Matched Vulkan ABBA benchmark and bit-exact oracle for spv_wg_to_subgroup."""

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sweep"))
from spv_coherent import instructions  # noqa: E402
from spv_wg_to_subgroup import (  # noqa: E402
    OP_CONTROL_BARRIER,
    OP_LOAD,
    OP_SHUFFLE,
    OP_SHUFFLE_XOR,
    OP_STORE,
    OP_VARIABLE,
    SC_WORKGROUP,
    fold,
)

LOCAL = 64
MASK32 = 0xFFFFFFFF


def _base_header(extra_types="", extra_consts="", extra_vars="", extra_entry=""):
    return f"""OpCapability Shader
OpCapability GroupNonUniform
OpCapability GroupNonUniformShuffle
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %sgid %lane %sgsize %inb %out{extra_entry}
OpExecutionMode %main LocalSize {LOCAL} 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %sgid BuiltIn SubgroupId
OpDecorate %lane BuiltIn SubgroupLocalInvocationId
OpDecorate %sgsize BuiltIn SubgroupSize
OpDecorate %arr ArrayStride 4
OpMemberDecorate %blk 0 Offset 0
OpDecorate %blk Block
OpDecorate %inb DescriptorSet 0
OpDecorate %inb Binding 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 1
%void = OpTypeVoid
%bool = OpTypeBool
%u32 = OpTypeInt 32 0
%v3 = OpTypeVector %u32 3
%arr = OpTypeRuntimeArray %u32
%blk = OpTypeStruct %arr
%bp = OpTypePointer StorageBuffer %blk
%up = OpTypePointer StorageBuffer %u32
%gp = OpTypePointer Input %v3
%ip = OpTypePointer Input %u32
%c0 = OpConstant %u32 0
%c1 = OpConstant %u32 1
%c2 = OpConstant %u32 2
%c3 = OpConstant %u32 3
%c4 = OpConstant %u32 4
%c64 = OpConstant %u32 {LOCAL}
%sem = OpConstant %u32 264
{extra_types}{extra_consts}%fn = OpTypeFunction %void
%gid = OpVariable %gp Input
%sgid = OpVariable %ip Input
%lane = OpVariable %ip Input
%sgsize = OpVariable %ip Input
%inb = OpVariable %bp StorageBuffer
%out = OpVariable %bp StorageBuffer
{extra_vars}"""


def assembly_wg_rotations(rounds=8):
    """1D Workgroup array performing `rounds` intra-subgroup rotations.

    Output stores 4 u32 words per invocation: [sg_id, lane, sg_size, result]
    so the independent CPU oracle verifies exact parity for any hardware SubgroupSize.
    """
    hdr = _base_header(
        extra_types="%wgarr = OpTypeArray %u32 %c64\n"
                    "%wgp = OpTypePointer Workgroup %wgarr\n"
                    "%wgep = OpTypePointer Workgroup %u32\n",
        extra_vars="%tile = OpVariable %wgp Workgroup\n",
        extra_entry=" %tile",
    )
    lines = [
        hdr,
        "%main = OpFunction %void None %fn",
        "%entry = OpLabel",
        "%g = OpLoad %v3 %gid",
        "%idx = OpCompositeExtract %u32 %g 0",
        "%sg = OpLoad %u32 %sgid",
        "%ln = OpLoad %u32 %lane",
        "%sz = OpLoad %u32 %sgsize",
        "%lmask = OpISub %u32 %sz %c1",
        "%sgbase = OpIMul %u32 %sg %sz",
        "%self_idx = OpIAdd %u32 %sgbase %ln",
        "%lane_p1 = OpIAdd %u32 %ln %c1",
        "%lane_p2 = OpIAdd %u32 %ln %c2",
        "%lane_p3 = OpIAdd %u32 %ln %c3",
        "%sp = OpAccessChain %up %inb %c0 %idx",
        "%val0 = OpLoad %u32 %sp",
    ]
    for r in range(rounds):
        rot = (r % 3) + 1
        lines.extend([
            f"%p{r} = OpAccessChain %wgep %tile %self_idx",
            f"OpStore %p{r} %val{r}",
            "OpControlBarrier %c2 %c2 %sem",
            f"%peer_lane{r} = OpBitwiseAnd %u32 %lane_p{rot} %lmask",
            f"%peer_idx{r} = OpIAdd %u32 %sgbase %peer_lane{r}",
            f"%q{r} = OpAccessChain %wgep %tile %peer_idx{r}",
            f"%pv{r} = OpLoad %u32 %q{r}",
            f"%val{r + 1} = OpIAdd %u32 %val{r} %pv{r}",
            "OpControlBarrier %c2 %c2 %sem",
        ])
    lines.extend([
        "%row = OpIMul %u32 %idx %c4",
        "%o1 = OpIAdd %u32 %row %c1",
        "%o2 = OpIAdd %u32 %row %c2",
        "%o3 = OpIAdd %u32 %row %c3",
        "%op0 = OpAccessChain %up %out %c0 %row",
        "%op1 = OpAccessChain %up %out %c0 %o1",
        "%op2 = OpAccessChain %up %out %c0 %o2",
        "%op3 = OpAccessChain %up %out %c0 %o3",
        "OpStore %op0 %sg",
        "OpStore %op1 %ln",
        "OpStore %op2 %sz",
        f"OpStore %op3 %val{rounds}",
        "OpReturn",
        "OpFunctionEnd",
    ])
    return "\n".join(lines) + "\n"


def assembly_wg_butterfly_loop(outer_reps=4):
    """Portable butterfly sum reduction loop in a 1D Workgroup array.

    For each outer rep, runs:
      for (off = sg_size >> 1; off > 0; off >>= 1) {
        tile[sg_base + lane] = v; barrier();
        v += tile[sg_base + (lane ^ off)]; barrier();
      }
    """
    hdr = _base_header(
        extra_types="%wgarr = OpTypeArray %u32 %c64\n"
                    "%wgp = OpTypePointer Workgroup %wgarr\n"
                    "%wgep = OpTypePointer Workgroup %u32\n",
        extra_consts=f"%creps = OpConstant %u32 {outer_reps}\n"
                     "%cmix = OpConstant %u32 2654435761\n",
        extra_vars="%tile = OpVariable %wgp Workgroup\n",
        extra_entry=" %tile",
    )
    return hdr + """%main = OpFunction %void None %fn
%entry = OpLabel
%g = OpLoad %v3 %gid
%idx = OpCompositeExtract %u32 %g 0
%sg = OpLoad %u32 %sgid
%ln = OpLoad %u32 %lane
%sz = OpLoad %u32 %sgsize
%sgbase = OpIMul %u32 %sg %sz
%self_idx = OpIAdd %u32 %sgbase %ln
%half_sz = OpShiftRightLogical %u32 %sz %c1
%sp = OpAccessChain %up %inb %c0 %idx
%v0 = OpLoad %u32 %sp
OpBranch %ohdr
%ohdr = OpLabel
%oi = OpPhi %u32 %c0 %entry %oinext %olatch
%oval = OpPhi %u32 %v0 %entry %oval_next %olatch
%ocond = OpULessThan %bool %oi %creps
OpLoopMerge %oexit %olatch None
OpBranchConditional %ocond %obody %oexit
%obody = OpLabel
%seed = OpBitwiseXor %u32 %oval %oi
OpBranch %ihdr
%ihdr = OpLabel
%off = OpPhi %u32 %half_sz %obody %off_next %ilatch
%val = OpPhi %u32 %seed %obody %val_next %ilatch
%icond = OpUGreaterThan %bool %off %c0
OpLoopMerge %iexit %ilatch None
OpBranchConditional %icond %ibody %iexit
%ibody = OpLabel
%wp = OpAccessChain %wgep %tile %self_idx
OpStore %wp %val
OpControlBarrier %c2 %c2 %sem
%peer_ln = OpBitwiseXor %u32 %ln %off
%peer_idx = OpIAdd %u32 %sgbase %peer_ln
%rp = OpAccessChain %wgep %tile %peer_idx
%pv = OpLoad %u32 %rp
%val_next = OpIAdd %u32 %val %pv
OpControlBarrier %c2 %c2 %sem
OpBranch %ilatch
%ilatch = OpLabel
%off_next = OpShiftRightLogical %u32 %off %c1
OpBranch %ihdr
%iexit = OpLabel
%mixed = OpIMul %u32 %val %cmix
%oval_next = OpBitwiseXor %u32 %mixed %ln
OpBranch %olatch
%olatch = OpLabel
%oinext = OpIAdd %u32 %oi %c1
OpBranch %ohdr
%oexit = OpLabel
%row = OpIMul %u32 %idx %c4
%o1 = OpIAdd %u32 %row %c1
%o2 = OpIAdd %u32 %row %c2
%o3 = OpIAdd %u32 %row %c3
%op0 = OpAccessChain %up %out %c0 %row
%op1 = OpAccessChain %up %out %c0 %o1
%op2 = OpAccessChain %up %out %c0 %o2
%op3 = OpAccessChain %up %out %c0 %o3
OpStore %op0 %sg
OpStore %op1 %ln
OpStore %op2 %sz
OpStore %op3 %oval
OpReturn
OpFunctionEnd
"""


def assembly_wg_2d_float():
    """2D Workgroup float array tile[sg_id][lane] doing ShuffleXor + lane-0 broadcast."""
    hdr = _base_header(
        extra_types="%f32 = OpTypeFloat 32\n"
                    "%row_t = OpTypeArray %f32 %c64\n"
                    "%mat_t = OpTypeArray %row_t %c64\n"
                    "%wgp = OpTypePointer Workgroup %mat_t\n"
                    "%wgep = OpTypePointer Workgroup %f32\n",
        extra_vars="%tile = OpVariable %wgp Workgroup\n",
        extra_entry=" %tile",
    )
    return hdr + """%main = OpFunction %void None %fn
%entry = OpLabel
%g = OpLoad %v3 %gid
%idx = OpCompositeExtract %u32 %g 0
%sg = OpLoad %u32 %sgid
%ln = OpLoad %u32 %lane
%sz = OpLoad %u32 %sgsize
%m1 = OpShiftRightLogical %u32 %sz %c1
%m2 = OpShiftRightLogical %u32 %sz %c2
%sp = OpAccessChain %up %inb %c0 %idx
%u0 = OpLoad %u32 %sp
%f0 = OpBitcast %f32 %u0
%wp0 = OpAccessChain %wgep %tile %sg %ln
OpStore %wp0 %f0
OpControlBarrier %c2 %c2 %sem
%ln1 = OpBitwiseXor %u32 %ln %m1
%rp1 = OpAccessChain %wgep %tile %sg %ln1
%p1 = OpLoad %f32 %rp1
%f1 = OpFAdd %f32 %f0 %p1
OpControlBarrier %c2 %c2 %sem
%wp1 = OpAccessChain %wgep %tile %sg %ln
OpStore %wp1 %f1
OpControlBarrier %c2 %c2 %sem
%ln2 = OpBitwiseXor %u32 %ln %m2
%rp2 = OpAccessChain %wgep %tile %sg %ln2
%p2 = OpLoad %f32 %rp2
%f2 = OpFAdd %f32 %f1 %p2
OpControlBarrier %c2 %c2 %sem
%wp2 = OpAccessChain %wgep %tile %sg %ln
OpStore %wp2 %f2
OpControlBarrier %c2 %c2 %sem
%rp0 = OpAccessChain %wgep %tile %sg %c0
%bcast = OpLoad %f32 %rp0
%f3 = OpFAdd %f32 %f2 %bcast
%res_u = OpBitcast %u32 %f3
%row = OpIMul %u32 %idx %c4
%o1 = OpIAdd %u32 %row %c1
%o2 = OpIAdd %u32 %row %c2
%o3 = OpIAdd %u32 %row %c3
%op0 = OpAccessChain %up %out %c0 %row
%op1 = OpAccessChain %up %out %c0 %o1
%op2 = OpAccessChain %up %out %c0 %o2
%op3 = OpAccessChain %up %out %c0 %o3
OpStore %op0 %sg
OpStore %op1 %ln
OpStore %op2 %sz
OpStore %op3 %res_u
OpReturn
OpFunctionEnd
"""


def _group_subgroups(raw_out, n_lanes):
    """Extract (sg_id, lane, sg_size) layout from device output and validate geometry."""
    words = struct.unpack(f"<{n_lanes * 4}I", raw_out)
    sgs = {}
    sg_size = None
    for idx in range(n_lanes):
        sg, ln, sz, _ = words[4 * idx:4 * idx + 4]
        if sg_size is None:
            sg_size = sz
        if sz != sg_size or sz == 0 or (sz & (sz - 1)) != 0 or ln >= sz:
            raise RuntimeError(f"invalid subgroup geometry at idx={idx}: sg={sg} ln={ln} sz={sz}")
        wg = idx // LOCAL
        key = (wg, sg)
        sgs.setdefault(key, {})[ln] = idx
    for key, mapping in sgs.items():
        if len(mapping) != sg_size:
            raise RuntimeError(f"incomplete subgroup {key}: {len(mapping)} != {sg_size}")
    return sg_size, sgs


def oracle_rotations(values, layout_out, rounds=8):
    n = len(values)
    sg_size, sgs = _group_subgroups(layout_out, n)
    out = [0] * (n * 4)
    mask = sg_size - 1
    for (_, sg), lane_to_idx in sgs.items():
        cur = [values[lane_to_idx[ln]] for ln in range(sg_size)]
        for r in range(rounds):
            rot = (r % 3) + 1
            cur = [(cur[ln] + cur[(ln + rot) & mask]) & MASK32 for ln in range(sg_size)]
        for ln in range(sg_size):
            idx = lane_to_idx[ln]
            out[4 * idx:4 * idx + 4] = [sg, ln, sg_size, cur[ln]]
    return struct.pack(f"<{len(out)}I", *out)


def oracle_butterfly(values, layout_out, outer_reps=4):
    n = len(values)
    sg_size, sgs = _group_subgroups(layout_out, n)
    out = [0] * (n * 4)
    for (_, sg), lane_to_idx in sgs.items():
        cur = [values[lane_to_idx[ln]] for ln in range(sg_size)]
        for oi in range(outer_reps):
            cur = [v ^ oi for v in cur]
            off = sg_size >> 1
            while off > 0:
                cur = [(cur[ln] + cur[ln ^ off]) & MASK32 for ln in range(sg_size)]
                off >>= 1
            cur = [(((cur[ln] * 2654435761) & MASK32) ^ ln) for ln in range(sg_size)]
        for ln in range(sg_size):
            idx = lane_to_idx[ln]
            out[4 * idx:4 * idx + 4] = [sg, ln, sg_size, cur[ln]]
    return struct.pack(f"<{len(out)}I", *out)


def _f32_add(a_bits, b_bits):
    a = struct.unpack("<f", struct.pack("<I", a_bits))[0]
    b = struct.unpack("<f", struct.pack("<I", b_bits))[0]
    return struct.unpack("<I", struct.pack("<f", a + b))[0]


def oracle_2d_float(values, layout_out):
    n = len(values)
    sg_size, sgs = _group_subgroups(layout_out, n)
    out = [0] * (n * 4)
    m1, m2 = sg_size >> 1, sg_size >> 2
    for (_, sg), lane_to_idx in sgs.items():
        cur = [values[lane_to_idx[ln]] for ln in range(sg_size)]
        cur = [_f32_add(cur[ln], cur[ln ^ m1]) for ln in range(sg_size)]
        cur = [_f32_add(cur[ln], cur[ln ^ m2]) for ln in range(sg_size)]
        bcast = cur[0]
        cur = [_f32_add(cur[ln], bcast) for ln in range(sg_size)]
        for ln in range(sg_size):
            idx = lane_to_idx[ln]
            out[4 * idx:4 * idx + 4] = [sg, ln, sg_size, cur[ln]]
    return struct.pack(f"<{len(out)}I", *out)


def module_stats(data):
    words = struct.unpack(f"<{len(data) // 4}I", data)
    active = False
    ops = Counter()
    wg_vars = 0
    for _, op, a in instructions(words):
        if op == OP_VARIABLE and len(a) >= 3 and a[2] == SC_WORKGROUP:
            wg_vars += 1
        if op == 54:
            active = True
        if active:
            ops[op] += 1
        if op == 56:
            active = False
    return {
        "function_ops": sum(ops.values()),
        "wg_vars": wg_vars,
        "loads": ops[OP_LOAD],
        "stores": ops[OP_STORE],
        "barriers": ops[OP_CONTROL_BARRIER],
        "shuffles": ops[OP_SHUFFLE],
        "shuffle_xors": ops[OP_SHUFFLE_XOR],
    }


def _run_m2v(runner, module, groups, iters, warmup, inp, blank, dump):
    cmd = [
        str(runner), str(module), "main", str(groups), "1", "1",
        "--iters", str(iters), "--warmup", str(warmup),
        "--buf", str(inp), "--buf", str(blank), "--dump", f"1:{dump}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"m2v-run failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1]), dump.read_bytes()


def bench_case(name, asm, values, oracle_fn, runner, out_dir, groups, iters, cycles):
    cdir = out_dir / name
    cdir.mkdir(parents=True, exist_ok=True)
    src = cdir / "before.spvasm"
    mod_a = cdir / "before.spv"
    mod_b = cdir / "after.spv"
    src.write_text(asm, encoding="utf-8")
    subprocess.run(["spirv-as", "--target-env", "vulkan1.3", str(src), "-o", str(mod_a)], check=True)
    base = mod_a.read_bytes()
    cand, promoted_loads, removed_barriers = fold(base)
    if promoted_loads == 0 or removed_barriers == 0:
        raise RuntimeError(f"{name}: expected promoted_loads>0 and removed_barriers>0, got {(promoted_loads, removed_barriers)}")
    mod_b.write_bytes(cand)
    again, l2, b2 = fold(cand)
    if (l2, b2) != (0, 0) or again != cand:
        raise RuntimeError(f"{name}: pass not idempotent ({l2}, {b2})")
    for m in (mod_a, mod_b):
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", str(m)], check=True)
        subprocess.run(["spirv-dis", str(m), "-o", str(m.with_suffix(".spvasm"))], check=True)

    before_s, after_s = module_stats(base), module_stats(cand)
    inp = cdir / "input.bin"
    blank = cdir / "blank.bin"
    dump = cdir / "output.bin"
    inp.write_bytes(struct.pack(f"<{len(values)}I", *values))
    blank.write_bytes(bytes(len(values) * 16))

    # Primer run on baseline establishes device subgroup layout; independent oracle
    # then verifies BOTH baseline and candidate bit-for-bit on every arm.
    info0, layout_out = _run_m2v(runner, mod_a, groups, 1, 0, inp, blank, dump)
    device = info0["device"]
    expected = oracle_fn(values, layout_out)
    if layout_out != expected:
        raise RuntimeError(f"{name}: baseline itself disagreed with independent CPU oracle")

    def run_arm(mod):
        info, got = _run_m2v(runner, mod, groups, iters, 2, inp, blank, dump)
        if info["device"] != device:
            raise RuntimeError("Vulkan device changed mid-benchmark")
        if got != expected:
            raise RuntimeError(f"{name}: output diverged from independent CPU oracle")
        if not info["timing"]["timestamps"] or info["timing"]["gpu_us"] is None:
            raise RuntimeError("Vulkan device did not report GPU timestamps")
        return float(info["timing"]["gpu_us"])

    # One untimed primer per arm.
    run_arm(mod_a)
    run_arm(mod_b)

    rounds = []
    a_times, b_times, ratios = [], [], []
    for _ in range(cycles):
        a1 = run_arm(mod_a)
        b1 = run_arm(mod_b)
        b2_t = run_arm(mod_b)
        a2 = run_arm(mod_a)
        ratio = (a1 + a2) / (b1 + b2_t)
        rounds.append({"a1_us": a1, "b1_us": b1, "b2_us": b2_t, "a2_us": a2, "ratio": ratio})
        a_times.extend((a1, a2))
        b_times.extend((b1, b2_t))
        ratios.append(ratio)

    res = {
        "name": name,
        "device": device,
        "groups": groups,
        "local_size": LOCAL,
        "iters": iters,
        "cycles": cycles,
        "promoted_loads": promoted_loads,
        "removed_barriers": removed_barriers,
        "before": {**before_s, "sha256": sha256(base).hexdigest()},
        "after": {**after_s, "sha256": sha256(cand).hexdigest()},
        "oracle_sha256": sha256(expected).hexdigest(),
        "order": "ABBA",
        "baseline_median_us": median(a_times),
        "candidate_median_us": median(b_times),
        "paired_median_speedup": median(ratios),
        "paired_speedups": ratios,
        "faster_pairs": sum(r > 1.0 for r in ratios),
        "rounds": rounds,
    }
    print(
        f"{name}: promoted_loads={promoted_loads} removed_barriers={removed_barriers} "
        f"barriers {before_s['barriers']} -> {after_s['barriers']} "
        f"wg_vars {before_s['wg_vars']} -> {after_s['wg_vars']}; "
        f"{median(a_times):.1f} -> {median(b_times):.1f} us; "
        f"{median(ratios):.3f}x paired median ({res['faster_pairs']}/{cycles})"
    )
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runner", type=Path, required=True, help="Path to compiled m2v-run binary")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for modules and receipt.json")
    ap.add_argument("--groups", type=int, default=128)
    ap.add_argument("--iters", type=int, default=16)
    ap.add_argument("--cycles", type=int, default=9)
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    runner = args.runner.resolve()
    n = args.groups * LOCAL

    rng = Random(181282)
    u32_vals = [rng.getrandbits(32) for _ in range(n)]
    # Exact dyadic floats (k / 16.0) so FP32 addition is bit-exact across CPU and Vulkan.
    f32_vals = [
        struct.unpack("<I", struct.pack("<f", ((i % 31) - 15) * 0.25))[0]
        for i in range(n)
    ]

    cases = {
        "wg_subgroup_rotations": bench_case(
            "wg_subgroup_rotations",
            assembly_wg_rotations(8),
            u32_vals,
            lambda v, lo: oracle_rotations(v, lo, 8),
            runner, out, args.groups, args.iters, args.cycles,
        ),
        "wg_butterfly_reduce_loop": bench_case(
            "wg_butterfly_reduce_loop",
            assembly_wg_butterfly_loop(4),
            u32_vals,
            lambda v, lo: oracle_butterfly(v, lo, 4),
            runner, out, args.groups, args.iters, args.cycles,
        ),
        "wg_2d_float_exchange": bench_case(
            "wg_2d_float_exchange",
            assembly_wg_2d_float(),
            f32_vals,
            oracle_2d_float,
            runner, out, args.groups, args.iters, args.cycles,
        ),
    }

    receipt = {
        "scope": "synthetic Vulkan intra-subgroup Workgroup exchange benchmarks on reported device (software lavapipe, not physical GPU or end-to-end model throughput)",
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "lp_num_threads": os.environ.get("LP_NUM_THREADS"),
        "spirv_val": subprocess.check_output(["spirv-val", "--version"], text=True).splitlines()[0],
        "cases": cases,
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
