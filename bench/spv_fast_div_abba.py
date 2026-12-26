#!/usr/bin/env python3
"""Matched Vulkan ABBA benchmark and bit-exact oracle for spv_fast_div."""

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
from spv_fast_div import OP_UDIV, OP_UMOD, OP_UMUL_EXTENDED, fold  # noqa: E402

LOCAL = 64
MASK32 = 0xFFFFFFFF


def _header(extra_consts=""):
    return f"""OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %inb %params %out
OpExecutionMode %main LocalSize {LOCAL} 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %arr ArrayStride 4
OpMemberDecorate %blk 0 Offset 0
OpDecorate %blk Block
OpDecorate %inb DescriptorSet 0
OpDecorate %inb Binding 0
OpDecorate %params DescriptorSet 0
OpDecorate %params Binding 1
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 2
%void = OpTypeVoid
%bool = OpTypeBool
%u32 = OpTypeInt 32 0
%v3 = OpTypeVector %u32 3
%arr = OpTypeRuntimeArray %u32
%blk = OpTypeStruct %arr
%bp = OpTypePointer StorageBuffer %blk
%up = OpTypePointer StorageBuffer %u32
%gp = OpTypePointer Input %v3
%fn = OpTypeFunction %void
%c0 = OpConstant %u32 0
%c1 = OpConstant %u32 1
%c2 = OpConstant %u32 2
%cmul = OpConstant %u32 1664525
%cadd = OpConstant %u32 1013904223
{extra_consts}%gid = OpVariable %gp Input
%inb = OpVariable %bp StorageBuffer
%params = OpVariable %bp StorageBuffer
%out = OpVariable %bp StorageBuffer
"""


def assembly_loop_divmod_nd():
    """2-stage dynamic-stride div/mod decomposition inside a runtime-count loop.

    params[0] = d0, params[1] = d1, params[2] = trip_count.
    """
    return _header() + """%main = OpFunction %void None %fn
%entry = OpLabel
%g = OpLoad %v3 %gid
%idx = OpCompositeExtract %u32 %g 0
%p0 = OpAccessChain %up %params %c0 %c0
%d0 = OpLoad %u32 %p0
%p1 = OpAccessChain %up %params %c0 %c1
%d1 = OpLoad %u32 %p1
%p2 = OpAccessChain %up %params %c0 %c2
%iters = OpLoad %u32 %p2
%sp = OpAccessChain %up %inb %c0 %idx
%x0 = OpLoad %u32 %sp
OpBranch %hdr
%hdr = OpLabel
%i = OpPhi %u32 %c0 %entry %inext %latch
%acc = OpPhi %u32 %c0 %entry %accnext %latch
%x = OpPhi %u32 %x0 %entry %xnext %latch
%cond = OpULessThan %bool %i %iters
OpLoopMerge %exit %latch None
OpBranchConditional %cond %body %exit
%body = OpLabel
%q0 = OpUDiv %u32 %x %d0
%r0 = OpUMod %u32 %x %d0
%q1 = OpUDiv %u32 %q0 %d1
%r1 = OpUMod %u32 %q0 %d1
%t0 = OpBitwiseXor %u32 %q1 %r0
%t1 = OpIAdd %u32 %t0 %r1
%accnext = OpIAdd %u32 %acc %t1
%xm = OpIMul %u32 %x %cmul
%xnext = OpIAdd %u32 %xm %cadd
OpBranch %latch
%latch = OpLabel
%inext = OpIAdd %u32 %i %c1
OpBranch %hdr
%exit = OpLabel
%op = OpAccessChain %up %out %c0 %idx
OpStore %op %acc
OpReturn
OpFunctionEnd
"""


def assembly_loop_udiv_only():
    """Single runtime-divisor OpUDiv inside a 64-step loop."""
    return _header("%c64 = OpConstant %u32 64\n") + """%main = OpFunction %void None %fn
%entry = OpLabel
%g = OpLoad %v3 %gid
%idx = OpCompositeExtract %u32 %g 0
%p0 = OpAccessChain %up %params %c0 %c0
%d0 = OpLoad %u32 %p0
%sp = OpAccessChain %up %inb %c0 %idx
%x0 = OpLoad %u32 %sp
OpBranch %hdr
%hdr = OpLabel
%i = OpPhi %u32 %c0 %entry %inext %latch
%acc = OpPhi %u32 %c0 %entry %accnext %latch
%x = OpPhi %u32 %x0 %entry %xnext %latch
%cond = OpULessThan %bool %i %c64
OpLoopMerge %exit %latch None
OpBranchConditional %cond %body %exit
%body = OpLabel
%q = OpUDiv %u32 %x %d0
%accnext = OpIAdd %u32 %acc %q
%xm = OpIMul %u32 %x %cmul
%xnext = OpIAdd %u32 %xm %cadd
OpBranch %latch
%latch = OpLabel
%inext = OpIAdd %u32 %i %c1
OpBranch %hdr
%exit = OpLabel
%op = OpAccessChain %up %out %c0 %idx
OpStore %op %acc
OpReturn
OpFunctionEnd
"""


def assembly_straight_line_multi_div(count=8):
    """Unrolled straight-line block dividing `count` distinct values by one runtime divisor."""
    lines = [
        _header(),
        "%main = OpFunction %void None %fn",
        "%entry = OpLabel",
        "%g = OpLoad %v3 %gid",
        "%idx = OpCompositeExtract %u32 %g 0",
        "%p0 = OpAccessChain %up %params %c0 %c0",
        "%d0 = OpLoad %u32 %p0",
        "%sp = OpAccessChain %up %inb %c0 %idx",
        "%x0 = OpLoad %u32 %sp",
        "%acc0 = OpCopyObject %u32 %c0",
    ]
    for k in range(count):
        lines.extend([
            f"%q{k} = OpUDiv %u32 %x{k} %d0",
            f"%r{k} = OpUMod %u32 %x{k} %d0",
            f"%mix{k} = OpBitwiseXor %u32 %q{k} %r{k}",
            f"%acc{k + 1} = OpIAdd %u32 %acc{k} %mix{k}",
            f"%xm{k} = OpIMul %u32 %x{k} %cmul",
            f"%x{k + 1} = OpIAdd %u32 %xm{k} %cadd",
        ])
    lines.extend([
        "%op = OpAccessChain %up %out %c0 %idx",
        f"OpStore %op %acc{count}",
        "OpReturn",
        "OpFunctionEnd",
    ])
    return "\n".join(lines) + "\n"


def oracle_loop_divmod_nd(values, d0, d1, trips):
    out = []
    for x in values:
        acc = 0
        for _ in range(trips):
            q0, r0 = divmod(x, d0)
            q1, r1 = divmod(q0, d1)
            acc = (acc + (((q1 ^ r0) + r1) & MASK32)) & MASK32
            x = (x * 1664525 + 1013904223) & MASK32
        out.append(acc)
    return struct.pack(f"<{len(out)}I", *out)


def oracle_loop_udiv_only(values, d0, trips=64):
    out = []
    for x in values:
        acc = 0
        for _ in range(trips):
            acc = (acc + (x // d0)) & MASK32
            x = (x * 1664525 + 1013904223) & MASK32
        out.append(acc)
    return struct.pack(f"<{len(out)}I", *out)


def oracle_straight_line_multi_div(values, d0, count=8):
    out = []
    for x in values:
        acc = 0
        for _ in range(count):
            q, r = divmod(x, d0)
            acc = (acc + (q ^ r)) & MASK32
            x = (x * 1664525 + 1013904223) & MASK32
        out.append(acc)
    return struct.pack(f"<{len(out)}I", *out)


def function_stats(data):
    active = False
    ops = Counter()
    for _, op, _ in instructions(struct.unpack(f"<{len(data) // 4}I", data)):
        if op == 54:
            active = True
        if active:
            ops[op] += 1
        if op == 56:
            active = False
    return {
        "function_ops": sum(ops.values()),
        "udivs": ops[OP_UDIV],
        "umods": ops[OP_UMOD],
        "umul_extended": ops[OP_UMUL_EXTENDED],
    }


def _run_m2v(runner, module, groups, iters, warmup, bufs, dump_path):
    cmd = [
        str(runner), str(module), "main", str(groups), "1", "1",
        "--iters", str(iters), "--warmup", str(warmup),
    ]
    for b in bufs:
        cmd += ["--buf", str(b)]
    cmd += ["--dump", f"{len(bufs) - 1}:{dump_path}"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"m2v-run failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1]), dump_path.read_bytes()


def verify_boundary_parity(runner, out_dir, module_after):
    """Run transformed loop_divmod_nd across extreme divisors and 0-trip d=0 on Vulkan."""
    boundary_divisors = [
        (1, 1, 8),
        (2, 3, 8),
        (7, 13, 8),
        (65535, 65537, 8),
        (0x7FFFFFFF, 0x80000000, 8),
        (0x80000001, 0xFFFFFFFF, 8),
        (0, 0, 0),  # 0-trip loop with d=0 must not trap or produce wrong output
    ]
    edge_inputs = [
        0, 1, 2, 3, 6, 7, 8, 12, 13, 14, 65534, 65535, 65536, 65537,
        0x7FFFFFFE, 0x7FFFFFFF, 0x80000000, 0x80000001, 0x80000002,
        0xFFFFFFFE, 0xFFFFFFFF,
    ]
    rng = Random(99)
    while len(edge_inputs) < LOCAL:
        edge_inputs.append(rng.getrandbits(32))

    inp = out_dir / "boundary_in.bin"
    prm = out_dir / "boundary_params.bin"
    blank = out_dir / "boundary_blank.bin"
    dump = out_dir / "boundary_dump.bin"
    inp.write_bytes(struct.pack(f"<{LOCAL}I", *edge_inputs))
    blank.write_bytes(bytes(LOCAL * 4))

    checked = []
    for d0, d1, trips in boundary_divisors:
        prm.write_bytes(struct.pack("<3I", d0, d1, trips))
        expected = bytes(LOCAL * 4) if trips == 0 else oracle_loop_divmod_nd(edge_inputs, d0, d1, trips)
        _, got = _run_m2v(runner, module_after, 1, 1, 0, [inp, prm, blank], dump)
        if got != expected:
            raise RuntimeError(f"boundary parity mismatch for d0={d0}, d1={d1}, trips={trips}")
        checked.append({"d0": d0, "d1": d1, "trips": trips, "sha256": sha256(got).hexdigest()})
    return checked


def bench_case(name, asm, params, oracle_fn, runner, out_dir, groups, iters, cycles):
    cdir = out_dir / name
    cdir.mkdir(parents=True, exist_ok=True)
    src = cdir / "before.spvasm"
    mod_a = cdir / "before.spv"
    mod_b = cdir / "after.spv"
    src.write_text(asm, encoding="utf-8")
    subprocess.run(["spirv-as", "--target-env", "vulkan1.3", str(src), "-o", str(mod_a)], check=True)
    base = mod_a.read_bytes()
    cand, rewritten = fold(base)
    if rewritten == 0:
        raise RuntimeError(f"{name}: expected rewrites > 0")
    mod_b.write_bytes(cand)
    # Verify idempotency directly.
    again, count2 = fold(cand)
    if count2 != 0 or again != cand:
        raise RuntimeError(f"{name}: pass was not idempotent (count2={count2})")
    for m in (mod_a, mod_b):
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", str(m)], check=True)
        subprocess.run(["spirv-dis", str(m), "-o", str(m.with_suffix(".spvasm"))], check=True)

    before_s, after_s = function_stats(base), function_stats(cand)
    rng = Random(18128 + len(name))
    n = groups * LOCAL
    values = [rng.getrandbits(32) for _ in range(n)]
    expected = oracle_fn(values)

    inp = cdir / "input.bin"
    prm = cdir / "params.bin"
    blank = cdir / "blank.bin"
    dump = cdir / "output.bin"
    inp.write_bytes(struct.pack(f"<{n}I", *values))
    prm.write_bytes(struct.pack(f"<{len(params)}I", *params))
    blank.write_bytes(bytes(len(expected)))

    device = None
    rounds = []
    a_times, b_times = [], []
    ratios = []

    def run_arm(mod):
        nonlocal device
        info, got = _run_m2v(runner, mod, groups, iters, 2, [inp, prm, blank], dump)
        if device is None:
            device = info["device"]
        if info["device"] != device:
            raise RuntimeError("Vulkan device changed mid-benchmark")
        if got != expected:
            raise RuntimeError(f"{name}: output diverged from independent Python oracle")
        if not info["timing"]["timestamps"] or info["timing"]["gpu_us"] is None:
            raise RuntimeError("Vulkan device did not report GPU timestamps")
        return float(info["timing"]["gpu_us"])

    # One untimed primer per arm.
    run_arm(mod_a)
    run_arm(mod_b)

    for _ in range(cycles):
        a1 = run_arm(mod_a)
        b1 = run_arm(mod_b)
        b2 = run_arm(mod_b)
        a2 = run_arm(mod_a)
        ratio = (a1 + a2) / (b1 + b2)
        rounds.append({"a1_us": a1, "b1_us": b1, "b2_us": b2, "a2_us": a2, "ratio": ratio})
        a_times.extend((a1, a2))
        b_times.extend((b1, b2))
        ratios.append(ratio)

    result = {
        "name": name,
        "device": device,
        "groups": groups,
        "local_size": LOCAL,
        "iters": iters,
        "cycles": cycles,
        "params": list(params),
        "rewritten_ops": rewritten,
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
    if name == "loop_divmod_nd":
        result["boundary_parity"] = verify_boundary_parity(runner, cdir, mod_b)
    print(
        f"{name}: rewritten={rewritten} "
        f"udiv+umod {before_s['udivs'] + before_s['umods']} -> {after_s['udivs'] + after_s['umods']} "
        f"umul_ext {before_s['umul_extended']} -> {after_s['umul_extended']}; "
        f"{median(a_times):.1f} -> {median(b_times):.1f} us; "
        f"{median(ratios):.3f}x paired median ({result['faster_pairs']}/{cycles})"
    )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runner", type=Path, required=True, help="Path to compiled m2v-run binary")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for modules and receipt.json")
    ap.add_argument("--groups", type=int, default=128)
    ap.add_argument("--iters", type=int, default=24)
    ap.add_argument("--cycles", type=int, default=9)
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    runner = args.runner.resolve()

    cases = {
        "loop_divmod_nd": bench_case(
            "loop_divmod_nd",
            assembly_loop_divmod_nd(),
            (13, 17, 32),
            lambda vals: oracle_loop_divmod_nd(vals, 13, 17, 32),
            runner, out, args.groups, args.iters, args.cycles,
        ),
        "loop_udiv_only": bench_case(
            "loop_udiv_only",
            assembly_loop_udiv_only(),
            (29,),
            lambda vals: oracle_loop_udiv_only(vals, 29, 64),
            runner, out, args.groups, args.iters, args.cycles,
        ),
        "straight_line_multi_div": bench_case(
            "straight_line_multi_div",
            assembly_straight_line_multi_div(8),
            (19,),
            lambda vals: oracle_straight_line_multi_div(vals, 19, 8),
            runner, out, args.groups, args.iters * 4, args.cycles,
        ),
    }

    receipt = {
        "scope": "synthetic Vulkan runtime-divisor division/modulo benchmarks on reported device (software lavapipe, not physical GPU or end-to-end model throughput)",
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "lp_num_threads": os.environ.get("LP_NUM_THREADS"),
        "spirv_val": subprocess.check_output(["spirv-val", "--version"], text=True).splitlines()[0],
        "cases": cases,
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
