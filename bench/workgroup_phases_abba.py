#!/usr/bin/env python3
"""Matched SPIR-V and Vulkan ABBA for paired Workgroup tile phases."""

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
from spv_workgroup_phases import fold  # noqa: E402

LOCAL, ROUNDS, MASK = 64, 12, 0xFFFFFFFF
BARRIER = "OpControlBarrier %scope %scope %acqrel"


def _salt(round_id):
    return (round_id * 0x9E3779B9) & MASK


def assembly(rounds=ROUNDS, local=LOCAL, tiles=2):
    parts = [f"""OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %lid %gid {' '.join(f'%tile{j}' for j in range(tiles))} %src %out
OpExecutionMode %main LocalSize {local} 1 1
OpDecorate %lid BuiltIn LocalInvocationId
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %words ArrayStride 4
OpMemberDecorate %buffer 0 Offset 0
OpDecorate %buffer Block
OpDecorate %src DescriptorSet 0
OpDecorate %src Binding 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 1
%void = OpTypeVoid
%uint = OpTypeInt 32 0
%v3 = OpTypeVector %uint 3
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%scope = OpConstant %uint 2
%mask = OpConstant %uint {local-1}
%size = OpConstant %uint {local}
%acqrel = OpConstant %uint 264
%tile_type = OpTypeArray %uint %size
%words = OpTypeRuntimeArray %uint
%buffer = OpTypeStruct %words
%bp = OpTypePointer StorageBuffer %buffer
%sbword = OpTypePointer StorageBuffer %uint
%wgword = OpTypePointer Workgroup %uint
%wg_tile = OpTypePointer Workgroup %tile_type
%coord = OpTypePointer Input %v3
%fn = OpTypeFunction %void
%lid = OpVariable %coord Input
%gid = OpVariable %coord Input
%src = OpVariable %bp StorageBuffer
%out = OpVariable %bp StorageBuffer"""]
    for j in range(tiles):
        parts.extend((f"%tile{j} = OpVariable %wg_tile Workgroup",
                      f"%peer{j} = OpConstant %uint {(j * 5 + 1) & (local - 1)}"))
    parts.extend(f"%s{i} = OpConstant %uint {_salt(i + 1)}" for i in range(rounds * tiles))
    parts.append("""%main = OpFunction %void None %fn
%entry = OpLabel
%local3 = OpLoad %v3 %lid
%lane = OpCompositeExtract %uint %local3 0
%global3 = OpLoad %v3 %gid
%idx = OpCompositeExtract %uint %global3 0
%srcword = OpAccessChain %sbword %src %zero %idx
%word = OpLoad %uint %srcword
%state0 = OpCopyObject %uint %word""")
    for j in range(tiles):
        parts.extend((f"%write{j} = OpAccessChain %wgword %tile{j} %lane",
                      f"%pn{j} = OpBitwiseXor %uint %lane %peer{j}",
                      f"%read{j} = OpAccessChain %wgword %tile{j} %pn{j}"))
    parts.append(BARRIER)
    for i in range(rounds):
        for j in range(tiles):
            parts.append(f"%v{i}_{j} = OpIAdd %uint %state{i} %s{i*tiles+j}")
        prev = f"%state{i}"
        for j in range(tiles):
            parts.extend((f"OpStore %write{j} %v{i}_{j}", BARRIER,
                          f"%r{i}_{j} = OpLoad %uint %read{j}"))
            acc = f"%state{i + 1}" if j == tiles - 1 else f"%d{i}_{j}"
            parts.append(f"{acc} = OpBitwiseXor %uint {prev} %r{i}_{j}")
            prev = acc
        parts.append(BARRIER)
    parts.append(f"""%dest = OpAccessChain %sbword %out %zero %idx
OpStore %dest %state{rounds}
OpReturn
OpFunctionEnd""")
    return "\n".join(parts) + "\n"


def function_ops(data):
    active = False
    counts = Counter()
    for _, op, _ in instructions(struct.unpack(f"<{len(data) // 4}I", data)):
        if op == 54:
            active = True
        if active:
            counts[op] += 1
        if op == 56:
            active = False
    return {"function_ops": counts.total(), "loads": counts[61], "stores": counts[62], "barriers": counts[224]}


def oracle(values, local, tiles):
    result = []
    for start in range(0, len(values), local):
        state = values[start:start + local]
        for i in range(ROUNDS):
            old = state[:]
            for j in range(tiles):
                salt = _salt(i * tiles + j + 1)
                peer = (j * 5 + 1) & (local - 1)
                state = [state[lane] ^ ((old[lane ^ peer] + salt) & MASK) for lane in range(local)]
        result.extend(state)
    return struct.pack(f"<{len(result)}I", *result)


def bench(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source, a, b = (out / name for name in ("before.spvasm", "before.spv", "after.spv"))
    source.write_text(assembly(local=args.local_size, tiles=args.tiles), encoding="utf-8")
    subprocess.run(["spirv-as", "--target-env", "vulkan1.3", source, "-o", a], check=True)
    original = a.read_bytes()
    candidate, count = fold(original)
    b.write_bytes(candidate)
    before, after = map(function_ops, (original, candidate))
    expected_fuses = ROUNDS * (args.tiles - 1)
    if (count != expected_fuses or before["barriers"] - after["barriers"] != expected_fuses
            or before["function_ops"] - after["function_ops"] != expected_fuses
            or before["loads"] != after["loads"] or before["stores"] != after["stores"]):
        raise RuntimeError(f"unexpected SPIR-V delta: {count=}, {before=}, {after=}")
    for module in (a, b):
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", module], check=True)
    subprocess.run(["spirv-dis", b, "-o", b.with_suffix(".spvasm")], check=True)

    rng = Random(3162)
    values = [rng.getrandbits(32) for _ in range(args.local_size * args.groups)]
    values[:args.local_size] = [0, MASK] * (args.local_size // 2)
    expected = oracle(values, args.local_size, args.tiles)
    inp, blank, dump = (out / name for name in ("input.bin", "blank.bin", "output.bin"))
    inp.write_bytes(struct.pack(f"<{len(values)}I", *values))
    blank.write_bytes(bytes(len(expected)))
    device = None

    def run(module):
        nonlocal device
        p = subprocess.run([args.runner.resolve(), module, "main", str(args.groups), "1", "1",
                            "--iters", str(args.iters), "--warmup", "2", "--buf", inp,
                            "--buf", blank, "--dump", f"1:{dump}"], capture_output=True,
                           text=True, check=False, timeout=60)
        if p.returncode:
            raise RuntimeError(p.stderr + p.stdout)
        result = json.loads(p.stdout.strip().splitlines()[-1])
        if device is None:
            device = result["device"]
        if device != result["device"] or dump.read_bytes() != expected:
            raise RuntimeError("device changed or result failed the independent tile oracle")
        if not result["timing"]["timestamps"] or not result["timing"]["gpu_us"]:
            raise RuntimeError("Vulkan device did not report dispatch timestamps")
        return result["timing"]

    rounds = [[run(m) for m in (a, b, b, a)] for _ in range(args.cycles)]
    paired = [(a1["gpu_us"] + a2["gpu_us"]) / (b1["gpu_us"] + b2["gpu_us"])
              for a1, b1, b2, a2 in rounds]
    receipt = {
        "scope": "synthetic independent Workgroup tiles; timestamps on reported Vulkan device",
        "device": device, "groups": args.groups, "local_size": args.local_size, "tiles_per_round": args.tiles,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "lp_num_threads": os.environ.get("LP_NUM_THREADS"), "phases_fused": count,
        "before": {**before, "sha256": sha256(original).hexdigest()},
        "after": {**after, "sha256": sha256(candidate).hexdigest()},
        "oracle_sha256": sha256(expected).hexdigest(), "order": "ABBA",
        "paired_median_speedup": median(paired), "paired_speedups": paired, "rounds": rounds,
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"SPIR-V function ops {before['function_ops']} → {after['function_ops']}; "
          f"barriers {before['barriers']} → {after['barriers']}; {len(values)} lanes exact; "
          f"{median(paired):.3f}× paired median ({sum(x > 1 for x in paired)}/{args.cycles})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runner", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--local-size", type=int, choices=(16, 32, 64, 128, 256), default=LOCAL)
    p.add_argument("--tiles", type=int, choices=(3, 4, 6), default=4)
    p.add_argument("--groups", type=int, default=256)
    p.add_argument("--iters", type=int, default=24)
    p.add_argument("--cycles", type=int, default=9)
    args = p.parse_args()
    if min(args.groups, args.iters, args.cycles) < 1:
        p.error("groups, iters and cycles must all be positive")
    bench(args)


if __name__ == "__main__":
    main()
