#!/usr/bin/env python3
"""Matched Vulkan timing and independent parity for subgroup existence queries.

Build m2v-run with the repo's C command (or use the CI runner). Pass a distinct
--out directory on the desired Vulkan device. On lavapipe timestamps are
software execution, not a physical GPU qualification.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sweep"))
from spv_coherent import instructions  # noqa: E402
from spv_subgroup_vote import optimize  # noqa: E402

LOCAL = 64
SITES = 16


def assembly(all_active=False):
    lines = ["""OpCapability Shader
OpCapability GroupNonUniform
OpCapability GroupNonUniformVote
OpCapability GroupNonUniformArithmetic
OpCapability GroupNonUniformBallot
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %sgid %input %out
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %sgid BuiltIn SubgroupId
OpDecorate %values ArrayStride 4
OpMemberDecorate %buffer 0 Offset 0
OpDecorate %buffer Block
OpDecorate %input DescriptorSet 0
OpDecorate %input Binding 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 1
%void = OpTypeVoid
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%uvec3 = OpTypeVector %uint 3
%uvec4 = OpTypeVector %uint 4
%values = OpTypeRuntimeArray %uint
%buffer = OpTypeStruct %values
%buffer_ptr = OpTypePointer StorageBuffer %buffer
%word_ptr = OpTypePointer StorageBuffer %uint
%gid_ptr = OpTypePointer Input %uvec3
%sgid_ptr = OpTypePointer Input %uint
%fn = OpTypeFunction %void
%gid = OpVariable %gid_ptr Input
%sgid = OpVariable %sgid_ptr Input
%input = OpVariable %buffer_ptr StorageBuffer
%out = OpVariable %buffer_ptr StorageBuffer"""]
    lines.extend(f"%c{i} = OpConstant %uint {i}" for i in range(SITES + 1))
    lines.extend(f"%flag{i} = OpConstant %uint {1 << i}" for i in range(2, SITES + 1))
    lines.append("""%main = OpFunction %void None %fn
%entry = OpLabel
%coord = OpLoad %uvec3 %gid
%idx = OpCompositeExtract %uint %coord 0
%sg = OpLoad %uint %sgid
%src = OpAccessChain %word_ptr %input %c0 %idx
%value = OpLoad %uint %src
%participation = OpUMod %uint %idx %c3
%active = OpINotEqual %bool %participation %c0
OpSelectionMerge %merge None
OpBranchConditional %active %run %merge
%run = OpLabel
%last = OpShiftRightLogical %uint %value %c16
%baseline_pred = OpINotEqual %bool %last %c0
%existing = OpGroupNonUniformAny %bool %c3 %baseline_pred
%acc0 = OpSelect %uint %existing %c1 %c0""")
    for i in range(SITES):
        lines.extend((f"%shift{i} = OpShiftRightLogical %uint %value %c{i}",
                      f"%bit{i} = OpBitwiseAnd %uint %shift{i} %c1",
                      f"%pred{i} = OpINotEqual %bool %bit{i} %c0"))
        if i % 2:
            lines.extend((f"%selected{i} = OpSelect %uint %pred{i} %c1 %c0",
                          f"%count{i} = OpGroupNonUniformIAdd %uint %c3 Reduce %selected{i}"))
        else:
            lines.extend((f"%ballot{i} = OpGroupNonUniformBallot %uvec4 %c3 %pred{i}",
                          f"%count{i} = OpGroupNonUniformBallotBitCount %uint %c3 Reduce %ballot{i}"))
        comparison = "OpIEqual" if i % 4 == 2 else "OpINotEqual"
        mask = "%c2" if i == 0 else f"%flag{i + 1}"
        lines.extend((f"%vote{i} = {comparison} %bool %count{i} %c0",
                      f"%result{i} = OpSelect %uint %vote{i} {mask} %c0",
                      f"%acc{i + 1} = OpBitwiseOr %uint %acc{i} %result{i}"))
    lines.append(f"""OpBranch %merge
%merge = OpLabel
%flags = OpPhi %uint %c0 %entry %acc{SITES} %run
%row = OpIMul %uint %idx %c2
%flagpos = OpIAdd %uint %row %c1
%sg_out = OpAccessChain %word_ptr %out %c0 %row
%flag_out = OpAccessChain %word_ptr %out %c0 %flagpos
OpStore %sg_out %sg
OpStore %flag_out %flags
OpReturn
OpFunctionEnd""")
    src = "\n".join(lines) + "\n"
    if all_active:
        src = src.replace("%active = OpINotEqual %bool %participation %c0",
                          "%active = OpINotEqual %bool %c1 %c0")
    return src


def _function_ops(data):
    ops = Counter()
    active = False
    for _, op, _ in instructions(struct.unpack(f"<{len(data) // 4}I", data)):
        if op == 54:
            active = True
        if active:
            ops[op] += 1
        if op == 56:
            active = False
    return ops


def _check(data, value, all_active):
    pairs = list(struct.iter_unpack("<II", data))
    if len(pairs) != len(value):
        raise RuntimeError("unexpected storage-buffer length")
    active = {}
    for i, (sg, _) in enumerate(pairs):
        if all_active or i % 3:  # disabled lanes must not vote
            key = (i // LOCAL, sg)
            active[key] = active.get(key, 0) | value[i]
    for i, (sg, got) in enumerate(pairs):
        want = 0
        if all_active or i % 3:
            bits = active[(i // LOCAL, sg)]
            want = (bits >> 16 != 0)
            for bit in range(SITES):
                vote = bool(bits & (1 << bit)) ^ (bit % 4 == 2)
                want |= vote << (bit + 1)
        if got != want:
            raise RuntimeError(f"lane {i}, subgroup {sg}: expected {want:#x}, got {got:#x}")


def bench(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    src, a, b = [out / name for name in ("before.spvasm", "before.spv", "after.spv")]
    src.write_text(assembly(args.all_active), encoding="utf-8")
    subprocess.run(["spirv-as", "--target-env", "vulkan1.3", src, "-o", a], check=True)
    base = a.read_bytes()
    candidate, count, coalesced = optimize(base)
    b.write_bytes(candidate)
    before, after = map(_function_ops, (base, candidate))
    expected_removed = 2 * count + coalesced - (after[168] - before[168])  # inverse vote needs LogicalNot
    if count < SITES - 3 or coalesced < SITES - 3 or before.total() - after.total() != expected_removed:
        raise RuntimeError(f"expected a packed group and {expected_removed} fewer function ops; "
                           f"got {count} folds, {coalesced} coalesced, {before.total() - after.total()} fewer ops")
    for spv in (a, b):
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", spv], check=True)
        if spv == b:
            subprocess.run(["spirv-dis", spv, "-o", spv.with_suffix(".spvasm")], check=True)

    n = LOCAL * args.groups
    rng = Random(481)
    values = []
    for i in range(n):
        cell = (i // LOCAL) % 4
        values.append(0 if cell == 0 else 0xFFFFFFFF if cell == 1 else
                      (1 << (i % 17)) if cell == 2 else rng.getrandbits(32))
    # A few otherwise-empty groups set only *inactive* lanes. Voting on a
    # different active mask would turn their answers from false to true.
    for i in range(0, n, 3):
        if not args.all_active and (i // LOCAL) % 4 == 0:
            values[i] = 0xFFFFFFFF
    inp, blank, dump = [out / name for name in ("input.bin", "blank.bin", "output.bin")]
    inp.write_bytes(struct.pack(f"<{n}I", *values))
    blank.write_bytes(bytes(n * 8))

    def run(spv):
        command = [args.runner.resolve(), spv, "main", str(args.groups), "1", "1",
                   "--iters", str(args.iters), "--warmup", "2", "--buf", inp, "--buf", blank,
                   "--dump", f"1:{dump}"]
        p = subprocess.run(command, capture_output=True, text=True, check=False, timeout=60)
        if p.returncode:
            raise RuntimeError(p.stderr + p.stdout)
        result = json.loads(p.stdout.strip().splitlines()[-1])
        data = dump.read_bytes()
        _check(data, values, args.all_active)
        if not result["timing"]["timestamps"] or not result["timing"]["gpu_us"]:
            raise RuntimeError("Vulkan device did not report usable dispatch timestamps")
        return {"device": result["device"], "timing": result["timing"],
                "sha256": sha256(data).hexdigest()}

    rounds = []
    for _ in range(args.cycles):
        rounds.append([run(spv) for spv in (a, b, b, a)])
    flat = [leg for row in rounds for leg in row]
    if any(leg["sha256"] != flat[0]["sha256"] or leg["device"] != flat[0]["device"] for leg in flat):
        raise RuntimeError("device changed or baseline/candidate raw output differs")
    pairs = [(r[0]["timing"]["gpu_us"] + r[3]["timing"]["gpu_us"]) /
             (r[1]["timing"]["gpu_us"] + r[2]["timing"]["gpu_us"]) for r in rounds]
    report = {
        "scope": "device timestamps on the reported Vulkan implementation for a synthetic subgroup shader",
        "before_function_ops": before.total(), "after_function_ops": after.total(),
        "before_opcodes": dict(before), "after_opcodes": dict(after), "folds": count, "coalesced": coalesced,
        "before_sha256": sha256(base).hexdigest(), "after_sha256": sha256(candidate).hexdigest(),
        "device": flat[0]["device"], "groups": args.groups, "local_size": LOCAL,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "lp_num_threads": os.environ.get("LP_NUM_THREADS"),
        "order": "ABBA", "all_active": args.all_active, "paired_median_speedup": median(pairs), "paired_speedups": pairs,
        "rounds": rounds,
    }
    (out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{before.total()} → {after.total()} SPIR-V function ops; {count} folds; "
          f"{coalesced} votes coalesced; all {n} lanes match the oracle and both arms; {median(pairs):.3f}× paired median")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=128)
    parser.add_argument("--iters", type=int, default=16)
    parser.add_argument("--cycles", type=int, default=7)
    parser.add_argument("--all-active", action="store_true", help="measure uniform participation instead of disabling every third invocation")
    args = parser.parse_args()
    if args.groups < 4 or args.iters < 1 or args.cycles < 1:
        parser.error("need at least four workgroups, one iteration and one cycle")
    bench(args)


if __name__ == "__main__":
    main()
