#!/usr/bin/env python3
"""Matched Vulkan timing and integer oracle for dead Workgroup stores."""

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
from spv_dead_wg_var import prune  # noqa: E402

LOCAL, DEAD, ITERS = 64, 8, 256
MASK = 0xFFFFFFFF


def assembly():
    lines = ["""OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %input %out %acc DEADS
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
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
%input = OpVariable %bp StorageBuffer
%out = OpVariable %bp StorageBuffer
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%limit = OpConstant %uint LIMIT
%acc = OpVariable %wgword Workgroup"""]
    lines.extend(f"%dead{i} = OpVariable %wgword Workgroup" for i in range(DEAD))
    lines.append("""%main = OpFunction %void None %fn
%entry = OpLabel
%gid3 = OpLoad %v3 %gid
%g = OpCompositeExtract %uint %gid3 0
%src = OpAccessChain %sbword %input %zero %g
%w = OpLoad %uint %src
OpBranch %loop
%loop = OpLabel
%i = OpPhi %uint %zero %entry %inext %loop
%v = OpPhi %uint %w %entry %vnext %loop
%vnext = OpIMul %uint %v %w
STORES
%inext = OpIAdd %uint %i %one
%more = OpULessThan %bool %inext %limit
OpLoopMerge %exit %loop None
OpBranchConditional %more %loop %exit
%exit = OpLabel
OpStore %acc %v
%last = OpLoad %uint %acc
%dst = OpAccessChain %sbword %out %zero %g
OpStore %dst %last
OpReturn
OpFunctionEnd""")
    text = "\n".join(lines) + "\n"
    stores = "\n".join(f"%carry{i} = OpISub %uint %vnext %i\nOpStore %dead{i} %carry{i}"
                       for i in range(DEAD))
    iface = " ".join(f"%dead{i}" for i in range(DEAD))
    return (text.replace("DEADS", iface).replace("LIMIT", str(ITERS))
            .replace("STORES", stores))


def function_ops(data):
    active = False
    n = variables = stores = 0
    for _, op, _ in instructions(struct.unpack(f"<{len(data) // 4}I", data)):
        if op == 54:
            active = True
        elif op == 56:
            active = False
        if active:
            n += 1
            stores += op == 62
        variables += op == 59
    return {"function_ops": n, "variables": variables, "stores": stores}


def bench(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source, before, after = (out / n for n in ("before.spvasm", "before.spv", "after.spv"))
    source.write_text(assembly(), encoding="utf-8")
    subprocess.run(["spirv-as", "--target-env", "vulkan1.3", source, "-o", before], check=True)
    raw = before.read_bytes()
    rewritten, variables, stores = prune(raw)
    after.write_bytes(rewritten)
    a_ops, b_ops = map(function_ops, (raw, rewritten))
    if (variables != DEAD or stores != DEAD
            or a_ops["variables"] - b_ops["variables"] != DEAD
            or a_ops["stores"] - b_ops["stores"] != DEAD):
        raise RuntimeError(f"unexpected IR delta: {variables=}, {stores=}, {a_ops=}, {b_ops=}")
    for spv in (before, after):
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", spv], check=True)
    subprocess.run(["spirv-dis", after, "-o", after.with_suffix(".spvasm")], check=True)

    rng = Random(8250)
    values = [rng.getrandbits(31) | 1 for _ in range(LOCAL * args.groups)]
    oracle = []
    for word in values:
        v = word
        for _ in range(ITERS - 1):
            v = (v * word) & MASK
        oracle.append(v)
    expected = struct.pack(f"<{len(oracle)}I", *oracle)
    inp, blank, dump = (out / n for n in ("input.bin", "blank.bin", "output.bin"))
    inp.write_bytes(struct.pack(f"<{len(values)}I", *values))
    blank.write_bytes(bytes(len(expected)))
    device = None

    def run(spv):
        nonlocal device
        pc = subprocess.run([args.runner.resolve(), spv, "main", str(args.groups), "1", "1",
                             "--iters", str(args.iters), "--warmup", "2", "--buf", inp,
                             "--buf", blank, "--dump", f"1:{dump}"],
                            capture_output=True, text=True, check=False, timeout=300)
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
        "scope": "synthetic loop-carried dead Workgroup stores, timestamps on reported Vulkan device",
        "device": device, "groups": args.groups, "local_size": LOCAL,
        "loop_iterations": ITERS, "dead_variables": variables,
        "dead_stores_removed": stores,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "lp_num_threads": os.environ.get("LP_NUM_THREADS"),
        "before": {**a_ops, "sha256": sha256(raw).hexdigest()},
        "after": {**b_ops, "sha256": sha256(rewritten).hexdigest()},
        "oracle_sha256": sha256(expected).hexdigest(), "order": "ABBA",
        "paired_median_speedup": median(ratios), "paired_speedups": ratios, "rounds": rounds,
    }
    (out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"SPIR-V function ops {a_ops['function_ops']} → {b_ops['function_ops']}; "
          f"dead Workgroup stores {stores} × {ITERS} iterations; "
          f"{args.groups} workgroups bit-exact; "
          f"{median(ratios):.3f}× paired median ({sum(x > 1 for x in ratios)}/{args.cycles})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runner", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--groups", type=int, default=128)
    p.add_argument("--iters", type=int, default=24)
    p.add_argument("--cycles", type=int, default=9)
    args = p.parse_args()
    if args.groups < 2 or args.iters < 1 or args.cycles < 1:
        p.error("need two groups and positive iterations and cycles")
    bench(args)


if __name__ == "__main__":
    main()
