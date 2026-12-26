#!/usr/bin/env python3
"""Matched Vulkan timing and integer oracle for subgroup atomic coalescing."""

import argparse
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
from spv_subgroup_atomic_coalesce import ATOMIC_IADD, GROUP_ELECT, GROUP_IADD, fold  # noqa: E402

LOCAL = 64
LOOPS = 16
MASK32 = 0xFFFFFFFF


def assembly_storage_loop():
    """64 lanes accumulate into per-workgroup StorageBuffer slot over a 16-step loop."""
    return f"""OpCapability Shader
OpCapability GroupNonUniform
OpCapability GroupNonUniformArithmetic
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %lid %wg %inb %out
OpExecutionMode %main LocalSize {LOCAL} 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %lid BuiltIn LocalInvocationId
OpDecorate %wg BuiltIn WorkgroupId
OpDecorate %words ArrayStride 4
OpMemberDecorate %buf 0 Offset 0
OpDecorate %buf Block
OpDecorate %inb DescriptorSet 0
OpDecorate %inb Binding 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 1
%void = OpTypeVoid
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%v3 = OpTypeVector %uint 3
%words = OpTypeRuntimeArray %uint
%buf = OpTypeStruct %words
%bp = OpTypePointer StorageBuffer %buf
%wp = OpTypePointer StorageBuffer %uint
%cp = OpTypePointer Input %v3
%fn = OpTypeFunction %void
%gid = OpVariable %cp Input
%lid = OpVariable %cp Input
%wg = OpVariable %cp Input
%inb = OpVariable %bp StorageBuffer
%out = OpVariable %bp StorageBuffer
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%cN = OpConstant %uint {LOOPS}
%dev = OpConstant %uint 1
%wgscope = OpConstant %uint 2
%acqrel = OpConstant %uint 72
%main = OpFunction %void None %fn
%entry = OpLabel
%g3 = OpLoad %v3 %gid
%idx = OpCompositeExtract %uint %g3 0
%l3 = OpLoad %v3 %lid
%local = OpCompositeExtract %uint %l3 0
%w3 = OpLoad %v3 %wg
%w = OpCompositeExtract %uint %w3 0
%dst = OpAccessChain %wp %out %c0 %w
%leader = OpIEqual %bool %local %c0
OpSelectionMerge %after_init None
OpBranchConditional %leader %init %after_init
%init = OpLabel
OpStore %dst %c0
OpBranch %after_init
%after_init = OpLabel
OpControlBarrier %wgscope %dev %acqrel
%src = OpAccessChain %wp %inb %c0 %idx
%v = OpLoad %uint %src
OpBranch %loop
%loop = OpLabel
%i = OpPhi %uint %c0 %after_init %inext %latch
%val = OpPhi %uint %v %after_init %vnext %latch
%cond = OpULessThan %bool %i %cN
OpLoopMerge %exit %latch None
OpBranchConditional %cond %body %exit
%body = OpLabel
%unused = OpAtomicIAdd %uint %dst %dev %c0 %val
OpBranch %latch
%latch = OpLabel
%vnext = OpShiftRightLogical %uint %val %c1
%inext = OpIAdd %uint %i %c1
OpBranch %loop
%exit = OpLabel
OpReturn
OpFunctionEnd
"""


def assembly_workgroup_divergent():
    """Divergent active mask (lane % 3 != 0) accumulating into a Workgroup scalar over a 16-step loop."""
    return f"""OpCapability Shader
OpCapability GroupNonUniform
OpCapability GroupNonUniformArithmetic
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %lid %wg %acc %inb %out
OpExecutionMode %main LocalSize {LOCAL} 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %lid BuiltIn LocalInvocationId
OpDecorate %wg BuiltIn WorkgroupId
OpDecorate %words ArrayStride 4
OpMemberDecorate %buf 0 Offset 0
OpDecorate %buf Block
OpDecorate %inb DescriptorSet 0
OpDecorate %inb Binding 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 1
%void = OpTypeVoid
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%v3 = OpTypeVector %uint 3
%words = OpTypeRuntimeArray %uint
%buf = OpTypeStruct %words
%bp = OpTypePointer StorageBuffer %buf
%wp = OpTypePointer StorageBuffer %uint
%wgp = OpTypePointer Workgroup %uint
%cp = OpTypePointer Input %v3
%fn = OpTypeFunction %void
%gid = OpVariable %cp Input
%lid = OpVariable %cp Input
%wg = OpVariable %cp Input
%acc = OpVariable %wgp Workgroup
%inb = OpVariable %bp StorageBuffer
%out = OpVariable %bp StorageBuffer
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%c3 = OpConstant %uint 3
%cN = OpConstant %uint {LOOPS}
%wgscope = OpConstant %uint 2
%acqrel = OpConstant %uint 264
%main = OpFunction %void None %fn
%entry = OpLabel
%l3 = OpLoad %v3 %lid
%local = OpCompositeExtract %uint %l3 0
%leader = OpIEqual %bool %local %c0
OpSelectionMerge %after_init None
OpBranchConditional %leader %init %after_init
%init = OpLabel
OpStore %acc %c0
OpBranch %after_init
%after_init = OpLabel
OpControlBarrier %wgscope %wgscope %acqrel
%g3 = OpLoad %v3 %gid
%idx = OpCompositeExtract %uint %g3 0
%src = OpAccessChain %wp %inb %c0 %idx
%v = OpLoad %uint %src
%mod3 = OpUMod %uint %idx %c3
%active = OpINotEqual %bool %mod3 %c0
OpSelectionMerge %after_work None
OpBranchConditional %active %loop_pre %after_work
%loop_pre = OpLabel
OpBranch %loop
%loop = OpLabel
%i = OpPhi %uint %c0 %loop_pre %inext %latch
%val = OpPhi %uint %v %loop_pre %vnext %latch
%cond = OpULessThan %bool %i %cN
OpLoopMerge %loop_exit %latch None
OpBranchConditional %cond %body %loop_exit
%body = OpLabel
%unused = OpAtomicIAdd %uint %acc %wgscope %c0 %val
OpBranch %latch
%latch = OpLabel
%vnext = OpShiftRightLogical %uint %val %c1
%inext = OpIAdd %uint %i %c1
OpBranch %loop
%loop_exit = OpLabel
OpBranch %after_work
%after_work = OpLabel
OpControlBarrier %wgscope %wgscope %acqrel
OpSelectionMerge %end None
OpBranchConditional %leader %write %end
%write = OpLabel
%sum = OpLoad %uint %acc
%w3 = OpLoad %v3 %wg
%w = OpCompositeExtract %uint %w3 0
%dst = OpAccessChain %wp %out %c0 %w
OpStore %dst %sum
OpBranch %end
%end = OpLabel
OpReturn
OpFunctionEnd
"""


def function_ops(data: bytes):
    active = False
    total = atomics = sg_reduce = sg_elect = 0
    for _, op, _ in instructions(struct.unpack(f"<{len(data) // 4}I", data)):
        if op == 54:
            active = True
        if active:
            total += 1
            atomics += op == ATOMIC_IADD
            sg_reduce += op == GROUP_IADD
            sg_elect += op == GROUP_ELECT
        if op == 56:
            active = False
    return {"function_ops": total, "atomic_adds": atomics, "sg_reduces": sg_reduce, "sg_elects": sg_elect}


def oracle_storage_loop(values, groups):
    out = []
    for g in range(groups):
        chunk = values[g * LOCAL:(g + 1) * LOCAL]
        out.append(sum(sum(w >> k for k in range(LOOPS)) for w in chunk) & MASK32)
    return out


def oracle_workgroup_divergent(values, groups):
    out = []
    for g in range(groups):
        total = 0
        base = g * LOCAL
        for lane in range(LOCAL):
            idx = base + lane
            if idx % 3 != 0:
                w = values[idx]
                total = (total + sum(w >> k for k in range(LOOPS))) & MASK32
        out.append(total)
    return out


def run_case(name, spvasm, args, out_dir, input_values, expected_words):
    out_dir.mkdir(parents=True, exist_ok=True)
    source, before, after = (out_dir / n for n in ("before.spvasm", "before.spv", "after.spv"))
    source.write_text(spvasm, encoding="utf-8")
    subprocess.run(["spirv-as", "--target-env", "vulkan1.3", source, "-o", before], check=True)
    raw = before.read_bytes()
    rewritten, count = fold(raw)
    after.write_bytes(rewritten)
    if count != 1 or fold(rewritten) != (rewritten, 0):
        raise RuntimeError(f"{name}: unexpected rewrite count={count} or non-idempotent")
    a_ops, b_ops = function_ops(raw), function_ops(rewritten)
    if b_ops["sg_reduces"] != 1 or b_ops["sg_elects"] != 1 or b_ops["atomic_adds"] != 1:
        raise RuntimeError(f"{name}: unexpected IR ops: {a_ops=} {b_ops=}")
    for spv in (before, after):
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", spv], check=True)
    subprocess.run(["spirv-dis", after, "-o", after.with_suffix(".spvasm")], check=True)

    inp = out_dir / "input.bin"
    inp.write_bytes(struct.pack(f"<{len(input_values)}I", *input_values))
    expected = struct.pack(f"<{len(expected_words)}I", *expected_words)
    blank = out_dir / "blank.bin"
    blank.write_bytes(bytes(len(expected)))
    dump = out_dir / "output.bin"

    device = None

    def dispatch(spv):
        nonlocal device
        pc = subprocess.run(
            [str(args.runner.resolve()), str(spv), "main", str(args.groups), "1", "1",
             "--iters", str(args.iters), "--warmup", "2",
             "--buf", str(inp), "--buf", str(blank), "--dump", f"1:{dump}"],
            capture_output=True, text=True, check=False, timeout=60,
        )
        if pc.returncode:
            raise RuntimeError(pc.stderr + pc.stdout)
        result = json.loads(pc.stdout.strip().splitlines()[-1])
        if device is None:
            device = result["device"]
        if dump.read_bytes() != expected or result["device"] != device:
            raise RuntimeError(f"{name}: output disagrees with integer oracle, or device changed")
        if not result["timing"]["timestamps"] or not result["timing"]["gpu_us"]:
            raise RuntimeError(f"{name}: device did not provide dispatch timestamps")
        return result["timing"]

    rounds = [[dispatch(spv) for spv in (before, after, after, before)] for _ in range(args.cycles)]
    ratios = [(a1["gpu_us"] + a2["gpu_us"]) / (b1["gpu_us"] + b2["gpu_us"])
              for a1, b1, b2, a2 in rounds]
    base_med = median([t["gpu_us"] for a1, _, _, a2 in rounds for t in (a1, a2)])
    cand_med = median([t["gpu_us"] for _, b1, b2, _ in rounds for t in (b1, b2)])
    return {
        "name": name,
        "device": device,
        "groups": args.groups,
        "local_size": LOCAL,
        "loops": LOOPS,
        "iters": args.iters,
        "atomics_coalesced": count,
        "before": {**a_ops, "sha256": sha256(raw).hexdigest()},
        "after": {**b_ops, "sha256": sha256(rewritten).hexdigest()},
        "oracle_sha256": sha256(expected).hexdigest(),
        "order": "ABBA",
        "base_median_gpu_us": base_med,
        "cand_median_gpu_us": cand_med,
        "paired_median_speedup": median(ratios),
        "faster_pairs": f"{sum(r > 1.0 for r in ratios)}/{args.cycles}",
        "paired_speedups": ratios,
        "rounds": rounds,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runner", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--groups", type=int, default=256)
    p.add_argument("--iters", type=int, default=24)
    p.add_argument("--cycles", type=int, default=9)
    args = p.parse_args()

    rng = Random(9401)
    values = [rng.getrandbits(32) for _ in range(LOCAL * args.groups)]
    # Force modular 32-bit wraparound in group 0 and zeros in group 1.
    values[:LOCAL] = [MASK32] * LOCAL
    values[LOCAL:2 * LOCAL] = [0] * LOCAL

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    s_res = run_case(
        "storage_loop_add",
        assembly_storage_loop(),
        args,
        out / "storage_loop_add",
        values,
        oracle_storage_loop(values, args.groups),
    )
    w_res = run_case(
        "workgroup_divergent_add",
        assembly_workgroup_divergent(),
        args,
        out / "workgroup_divergent_add",
        values,
        oracle_workgroup_divergent(values, args.groups),
    )

    report = {
        "scope": "synthetic Vulkan atomic accumulation benchmarks on reported device (software lavapipe in CI, not physical GPU)",
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "lp_num_threads": os.environ.get("LP_NUM_THREADS"),
        "cases": {"storage_loop_add": s_res, "workgroup_divergent_add": w_res},
    }
    (out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("| Fixture | Base median µs | PR median µs | Paired A/B | Faster pairs |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for row in (s_res, w_res):
        print(f"| {row['name']} | {row['base_median_gpu_us']:.2f} | "
              f"{row['cand_median_gpu_us']:.2f} | **{row['paired_median_speedup']:.3f}×** | "
              f"{row['faster_pairs']} |")


if __name__ == "__main__":
    main()
