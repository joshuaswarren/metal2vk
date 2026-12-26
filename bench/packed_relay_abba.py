#!/usr/bin/env python3
"""Compare packed subgroup relay IR and Vulkan device timestamps (ABBA)."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from statistics import median
import struct
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sweep"))
from spv_coherent import instructions  # noqa: E402
from spv_packed_relay import fold  # noqa: E402

LOCAL = 64
SITES = 24
MASK32 = 0xFFFFFFFF


def assembly():
    lines = ["""OpCapability Shader
OpCapability GroupNonUniform
OpCapability GroupNonUniformShuffle
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %lid %sgid %ss %input %out
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %lid BuiltIn SubgroupLocalInvocationId
OpDecorate %sgid BuiltIn SubgroupId
OpDecorate %ss BuiltIn SubgroupSize
OpDecorate %words ArrayStride 4
OpMemberDecorate %block 0 Offset 0
OpDecorate %block Block
OpDecorate %input DescriptorSet 0
OpDecorate %input Binding 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 1
%void = OpTypeVoid
%u32 = OpTypeInt 32 0
%v3 = OpTypeVector %u32 3
%words = OpTypeRuntimeArray %u32
%block = OpTypeStruct %words
%bp = OpTypePointer StorageBuffer %block
%wp = OpTypePointer StorageBuffer %u32
%gp = OpTypePointer Input %v3
%up = OpTypePointer Input %u32
%fn = OpTypeFunction %void
%zero = OpConstant %u32 0
%one = OpConstant %u32 1
%two = OpConstant %u32 2
%scope = OpConstant %u32 3
%width = OpConstant %u32 5
%sixteen = OpConstant %u32 16
%mask = OpConstant %u32 65535
%gid = OpVariable %gp Input
%lid = OpVariable %up Input
%sgid = OpVariable %up Input
%ss = OpVariable %up Input
%input = OpVariable %bp StorageBuffer
%out = OpVariable %bp StorageBuffer"""]
    for i in range(SITES):
        lines.append(f"%salt{i} = OpConstant %u32 {(i * 2779096485) & MASK32}")
        lines.append(f"%sh{i} = OpConstant %u32 {i + 1}")
    lines.append("""%main = OpFunction %void None %fn
%entry = OpLabel
%coord = OpLoad %v3 %gid
%idx = OpCompositeExtract %u32 %coord 0
%lane = OpLoad %u32 %lid
%sg = OpLoad %u32 %sgid
%size = OpLoad %u32 %ss
%lanemask = OpISub %u32 %size %one
%src = OpAccessChain %wp %input %zero %idx
%word = OpLoad %u32 %src
%acc0 = OpCopyObject %u32 %zero
%accB0 = OpCopyObject %u32 %zero""")
    for i in range(SITES):
        lines.append(f"""%w{i} = OpBitwiseXor %u32 %word %salt{i}
%rotate{i} = OpShiftRightLogical %u32 %word %sh{i}
%mix{i} = OpIAdd %u32 %lane %rotate{i}
%from{i} = OpBitwiseAnd %u32 %mix{i} %lanemask
%low{i} = OpBitwiseAnd %u32 %w{i} %mask
%high{i} = OpShiftRightLogical %u32 %w{i} %sixteen
%mL{i} = OpGroupNonUniformShuffle %u32 %scope %low{i} %from{i}
%mH{i} = OpGroupNonUniformShuffle %u32 %scope %high{i} %from{i}
%acc{i + 1} = OpBitwiseXor %u32 %acc{i} %mL{i}
%accB{i + 1} = OpBitwiseXor %u32 %accB{i} %mH{i}""")
    lines.append(f"""%row = OpIMul %u32 %idx %width
%lpos = OpIAdd %u32 %row %one
%spos = OpIAdd %u32 %row %two
%lopos = OpIAdd %u32 %row %scope
%hipos = OpIAdd %u32 %lopos %one
%saddr = OpAccessChain %wp %out %zero %row
%laddr = OpAccessChain %wp %out %zero %lpos
%szaddr = OpAccessChain %wp %out %zero %spos
%loaddr = OpAccessChain %wp %out %zero %lopos
%hiaddr = OpAccessChain %wp %out %zero %hipos
OpStore %saddr %sg
OpStore %laddr %lane
OpStore %szaddr %size
OpStore %loaddr %acc{SITES}
OpStore %hiaddr %accB{SITES}
OpReturn
OpFunctionEnd""")
    return "\n".join(lines) + "\n"


def function_ops(data):
    active = False
    n = shuffles = 0
    for _, op, _ in instructions(struct.unpack(f"<{len(data) // 4}I", data)):
        if op == 54:
            active = True
        if active:
            n += 1
            shuffles += op == 345
        if op == 56:
            active = False
    return {"function_ops": n, "subgroup_shuffles": shuffles}


def verify_oracle(raw, values):
    rows = list(struct.iter_unpack("<5I", raw))
    if len(rows) != len(values):
        raise RuntimeError("wrong output length")
    by_lane = {(i // LOCAL, sg, lane): values[i] for i, (sg, lane, _, _, _) in enumerate(rows)}
    if len(by_lane) != len(values):
        raise RuntimeError("duplicate subgroup lane in dispatch metadata")
    for i, (sg, lane, size, lo, hi) in enumerate(rows):
        expected_lo = expected_hi = 0
        for j in range(SITES):
            source_lane = (lane + (values[i] >> (j + 1))) & (size - 1)
            payload = by_lane[(i // LOCAL, sg, source_lane)] ^ ((j * 2779096485) & MASK32)
            expected_lo ^= payload & 0xFFFF
            expected_hi ^= payload >> 16
        if (lo, hi) != (expected_lo, expected_hi):
            raise RuntimeError(f"lane {i} has {lo:#x}/{hi:#x}, expected {expected_lo:#x}/{expected_hi:#x}")


def bench(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    src, before, after = [out / name for name in ("before.spvasm", "before.spv", "after.spv")]
    src.write_text(assembly(), encoding="utf-8")
    subprocess.run(["spirv-as", "--target-env", "vulkan1.3", src, "-o", before], check=True)
    base = before.read_bytes()
    candidate, folded = fold(base)
    after.write_bytes(candidate)
    a_ops, b_ops = map(function_ops, (base, candidate))
    if (folded < SITES - 3 or a_ops["function_ops"] - b_ops["function_ops"] != folded
            or a_ops["subgroup_shuffles"] - b_ops["subgroup_shuffles"] != folded):
        raise RuntimeError(f"unexpected matched counts: {folded=}, {a_ops=}, {b_ops=}")
    for spv in (before, after):
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", spv], check=True)
    subprocess.run(["spirv-dis", after, "-o", after.with_suffix(".spvasm")], check=True)

    count = LOCAL * args.groups
    rng = random.Random(9842)
    values = [0, 0xFFFFFFFF, 0x7FC18000, 0x00018001] + [rng.getrandbits(32) for _ in range(count - 4)]
    inp, blank, dump = [out / name for name in ("input.bin", "blank.bin", "output.bin")]
    inp.write_bytes(struct.pack(f"<{count}I", *values))
    blank.write_bytes(bytes(count * 20))
    reference = device = None

    def run(spv):
        nonlocal reference, device
        command = [args.runner.resolve(), spv, "main", str(args.groups), "1", "1",
                   "--iters", str(args.iters), "--warmup", "2", "--buf", inp, "--buf", blank,
                   "--dump", f"1:{dump}"]
        proc = subprocess.run(command, capture_output=True, text=True, check=False, timeout=60)
        if proc.returncode:
            raise RuntimeError(proc.stderr + proc.stdout)
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        data = dump.read_bytes()
        if reference is None:
            verify_oracle(data, values)
            reference, device = data, result["device"]
        if data != reference or result["device"] != device:
            raise RuntimeError("output bits or device differ across timing arms")
        if not result["timing"]["timestamps"] or not result["timing"]["gpu_us"]:
            raise RuntimeError("device did not provide dispatch timestamps")
        return result["timing"]

    rounds = [[run(spv) for spv in (before, after, after, before)] for _ in range(args.cycles)]
    speedups = [(a1["gpu_us"] + a2["gpu_us"]) / (b1["gpu_us"] + b2["gpu_us"])
                for a1, b1, b2, a2 in rounds]
    report = {
        "scope": "Vulkan device timestamps on a synthetic packed-word shuffle shader",
        "device": device, "groups": args.groups, "local_size": LOCAL,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "lp_num_threads": os.environ.get("LP_NUM_THREADS"), "pairs_folded": folded,
        "before": {**a_ops, "sha256": sha256(base).hexdigest()},
        "after": {**b_ops, "sha256": sha256(candidate).hexdigest()},
        "oracle_output_sha256": sha256(reference).hexdigest(), "order": "ABBA",
        "paired_median_speedup": median(speedups), "paired_speedups": speedups, "rounds": rounds,
    }
    (out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"SPIR-V function ops {a_ops['function_ops']} → {b_ops['function_ops']}; subgroup shuffles "
          f"{a_ops['subgroup_shuffles']} → {b_ops['subgroup_shuffles']}; {count} lanes exact; "
          f"{median(speedups):.3f}× paired median ({sum(x > 1 for x in speedups)}/{args.cycles})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--groups", type=int, default=256)
    parser.add_argument("--iters", type=int, default=45)
    parser.add_argument("--cycles", type=int, default=9)
    args = parser.parse_args()
    if args.groups < 1 or args.iters < 1 or args.cycles < 1:
        parser.error("groups, iterations and cycles must all be positive")
    bench(args)


if __name__ == "__main__":
    main()
