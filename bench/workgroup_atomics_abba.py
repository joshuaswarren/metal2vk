#!/usr/bin/env python3
"""Matched Vulkan timing and integer oracle for batched Workgroup atomics."""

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
from spv_workgroup_atomics import fold  # noqa: E402

LOCAL, SITES = 64, 12
MASK = 0xFFFFFFFF


def assembly():
    lines = ["""OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %lid %wg %acc %input %out
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %lid BuiltIn LocalInvocationId
OpDecorate %wg BuiltIn WorkgroupId
OpDecorate %words ArrayStride 4
OpMemberDecorate %buffer 0 Offset 0
OpDecorate %buffer Block
OpDecorate %input DescriptorSet 0
OpDecorate %input Binding 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 1
%void = OpTypeVoid
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%v3 = OpTypeVector %uint 3
%words = OpTypeRuntimeArray %uint
%buffer = OpTypeStruct %words
%bp = OpTypePointer StorageBuffer %buffer
%sbword = OpTypePointer StorageBuffer %uint
%wgword = OpTypePointer Workgroup %uint
%coord = OpTypePointer Input %v3
%fn = OpTypeFunction %void
%gid = OpVariable %coord Input
%lid = OpVariable %coord Input
%wg = OpVariable %coord Input
%acc = OpVariable %wgword Workgroup
%input = OpVariable %bp StorageBuffer
%out = OpVariable %bp StorageBuffer
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%scope = OpConstant %uint 2
%acqrel = OpConstant %uint 264"""]
    lines.extend(f"%shift{i} = OpConstant %uint {i}" for i in range(1, SITES, 2))
    lines.append("""%main = OpFunction %void None %fn
%entry = OpLabel
%local3 = OpLoad %v3 %lid
%local = OpCompositeExtract %uint %local3 0
%leader = OpIEqual %bool %local %zero
OpSelectionMerge %phase None
OpBranchConditional %leader %init %phase
%init = OpLabel
OpStore %acc %zero
OpBranch %phase
%phase = OpLabel
%global3 = OpLoad %v3 %gid
%global = OpCompositeExtract %uint %global3 0
%src = OpAccessChain %sbword %input %zero %global
%word = OpLoad %uint %src
OpControlBarrier %scope %scope %acqrel""")
    for i in range(SITES):
        value = "%one"
        if i % 2:
            lines.append(f"%delta{i} = OpShiftRightLogical %uint %word %shift{i}")
            value = f"%delta{i}"
        lines.append(f"%unused{i} = OpAtomicIAdd %uint %acc %scope %zero {value}")
    lines.append("""OpControlBarrier %scope %scope %acqrel
OpSelectionMerge %end None
OpBranchConditional %leader %write %end
%write = OpLabel
%sum = OpLoad %uint %acc
%group3 = OpLoad %v3 %wg
%group = OpCompositeExtract %uint %group3 0
%dst = OpAccessChain %sbword %out %zero %group
OpStore %dst %sum
OpBranch %end
%end = OpLabel
OpReturn
OpFunctionEnd""")
    return "\n".join(lines) + "\n"


def function_ops(data):
    active = False
    n = atomic = barriers = 0
    for _, op, _ in instructions(struct.unpack(f"<{len(data) // 4}I", data)):
        if op == 54:
            active = True
        if active:
            n += 1
            atomic += op == 234
            barriers += op == 224
        if op == 56:
            active = False
    return {"function_ops": n, "atomic_adds": atomic, "barriers": barriers}


def bench(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source, before, after = (out / n for n in ("before.spvasm", "before.spv", "after.spv"))
    source.write_text(assembly(), encoding="utf-8")
    subprocess.run(["spirv-as", "--target-env", "vulkan1.3", source, "-o", before], check=True)
    raw = before.read_bytes()
    rewritten, removed = fold(raw)
    after.write_bytes(rewritten)
    a_ops, b_ops = map(function_ops, (raw, rewritten))
    if (removed != SITES - 1 or a_ops["atomic_adds"] != SITES or b_ops["atomic_adds"] != 1
            or a_ops["function_ops"] - b_ops["function_ops"] != SITES // 2 - 1
            or a_ops["barriers"] != 2 or b_ops["barriers"] != 2):
        raise RuntimeError(f"unexpected IR delta: {removed=}, {a_ops=}, {b_ops=}")
    for spv in (before, after):
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", spv], check=True)
    subprocess.run(["spirv-dis", after, "-o", after.with_suffix(".spvasm")], check=True)

    rng = Random(8250)
    values = [rng.getrandbits(32) for _ in range(LOCAL * args.groups)]
    values[:LOCAL] = [MASK] * LOCAL  # explicitly exercise modular sum wraparound
    values[LOCAL:2 * LOCAL] = [0] * LOCAL
    oracle = []
    for first in range(0, len(values), LOCAL):
        total = sum(SITES // 2 + sum(word >> j for j in range(1, SITES, 2))
                    for word in values[first:first + LOCAL])
        oracle.append(total & MASK)
    expected = struct.pack(f"<{args.groups}I", *oracle)
    inp, blank, dump = (out / n for n in ("input.bin", "blank.bin", "output.bin"))
    inp.write_bytes(struct.pack(f"<{len(values)}I", *values))
    blank.write_bytes(bytes(len(expected)))
    device = None

    def run(spv):
        nonlocal device
        pc = subprocess.run([args.runner.resolve(), spv, "main", str(args.groups), "1", "1",
                             "--iters", str(args.iters), "--warmup", "2", "--buf", inp,
                             "--buf", blank, "--dump", f"1:{dump}"],
                            capture_output=True, text=True, check=False, timeout=60)
        if pc.returncode:
            raise RuntimeError(pc.stderr + pc.stdout)
        result = json.loads(pc.stdout.strip().splitlines()[-1])
        if device is None:
            device = result["device"]
        if dump.read_bytes() != expected or result["device"] != device:
            raise RuntimeError("workgroup result disagrees with integer oracle, or device changed")
        if not result["timing"]["timestamps"] or not result["timing"]["gpu_us"]:
            raise RuntimeError("device did not provide dispatch timestamps")
        return result["timing"]

    rounds = [[run(spv) for spv in (before, after, after, before)] for _ in range(args.cycles)]
    ratios = [(a1["gpu_us"] + a2["gpu_us"]) / (b1["gpu_us"] + b2["gpu_us"])
              for a1, b1, b2, a2 in rounds]
    report = {
        "scope": "synthetic workgroup accumulator, timestamps on reported Vulkan device",
        "device": device, "groups": args.groups, "local_size": LOCAL,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "lp_num_threads": os.environ.get("LP_NUM_THREADS"), "atomic_adds_removed": removed,
        "before": {**a_ops, "sha256": sha256(raw).hexdigest()},
        "after": {**b_ops, "sha256": sha256(rewritten).hexdigest()},
        "oracle_sha256": sha256(expected).hexdigest(), "order": "ABBA",
        "paired_median_speedup": median(ratios), "paired_speedups": ratios, "rounds": rounds,
    }
    (out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"SPIR-V function ops {a_ops['function_ops']} → {b_ops['function_ops']}; "
          f"atomic adds {SITES} → 1; {args.groups} workgroups bit-exact; "
          f"{median(ratios):.3f}× paired median ({sum(x > 1 for x in ratios)}/{args.cycles})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runner", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--groups", type=int, default=256)
    p.add_argument("--iters", type=int, default=24)
    p.add_argument("--cycles", type=int, default=9)
    args = p.parse_args()
    if args.groups < 2 or args.iters < 1 or args.cycles < 1:
        p.error("need two groups and positive iterations and cycles")
    bench(args)


if __name__ == "__main__":
    main()
