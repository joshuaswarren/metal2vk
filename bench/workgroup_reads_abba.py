#!/usr/bin/env python3
"""Compile one Vulkan tile shader, run the pass, and compare both modules."""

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
from spv_workgroup_reads import fold  # noqa: E402

LOCAL = 32
WIDTH = 1024
PHASES = 10
READS = 16
MASK = 0xFFFFFFFF


def shader():
    s = """#version 450
layout(local_size_x=32) in;
layout(set=0,binding=0,std430) readonly buffer Src { uint data[]; } src;
layout(set=0,binding=1,std430) writeonly buffer Out { uint data[]; } dst;
shared uint tile[1024];
void main(){
 uint lane=gl_LocalInvocationID.x, group=gl_WorkGroupID.x;
 for(uint r=0;r<32;r++) tile[r*32+lane]=src.data[group*1024+r*32+lane];
 barrier();
 uint a=0,b=0,c=0,d=0;
"""
    # Unrolled phases model repeated reads from a staged tile. Integer math
    # makes the independent oracle bit-exact without floating-point caveats.
    for phase in range(PHASES):
        for j in range(READS):
            var = "abcd"[j % 4]
            s += f" {var}=({var}*{31+phase})^(tile[(lane*17+{j*32})&1023]+{phase});\n"
        s += " barrier();\n"
    return s + " dst.data[group*32+lane]=(a+b)^(c+d);\n}\n"


def function_ops(data):
    active = False
    ops = Counter()
    for _, op, _ in instructions(struct.unpack(f"<{len(data) // 4}I", data)):
        if op == 54:
            active = True
        if active:
            ops[op] += 1
        if op == 56:
            active = False
    return {"function_ops": ops.total(), "loads": ops[61], "stores": ops[62],
            "barriers": ops[224], "access_chains": ops[65] + ops[66]}


def oracle(values):
    expected = []
    for start in range(0, len(values), WIDTH):
        for lane in range(LOCAL):
            row = [values[start + ((lane * 17 + j * 32) & (WIDTH - 1))] for j in range(READS)]
            state = [0, 0, 0, 0]
            for phase in range(PHASES):
                for j, v in enumerate(row):
                    k = j % 4
                    state[k] = ((state[k] * (31 + phase)) ^ (v + phase)) & MASK
            expected.append(((state[0] + state[1]) ^ (state[2] + state[3])) & MASK)
    return struct.pack(f"<{len(expected)}I", *expected)


def bench(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    src, a, b = (out / n for n in ("tile.comp", "before.spv", "after.spv"))
    src.write_text(shader(), encoding="utf-8")
    subprocess.run(["glslangValidator", "-V", "-Os", "--target-env", "vulkan1.3", src, "-o", a], check=True)
    base = a.read_bytes()
    candidate, loads, chains = fold(base)
    b.write_bytes(candidate)
    before, after = map(function_ops, (base, candidate))
    if (loads < (PHASES - 2) * READS or before["loads"] - after["loads"] != loads
            or before["access_chains"] - after["access_chains"] != chains
            or before["function_ops"] - after["function_ops"] != loads + chains
            or before["stores"] != after["stores"] or before["barriers"] != after["barriers"]):
        raise RuntimeError(f"unexpected transform: {loads=}, {chains=}, {before=}, {after=}")
    for module in (a, b):
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", module], check=True)
        subprocess.run(["spirv-dis", module, "-o", module.with_suffix(".spvasm")], check=True)

    rng = Random(17)
    values = [rng.getrandbits(32) for _ in range(args.groups * WIDTH)]
    expected = oracle(values)
    inp, blank, dump = (out / n for n in ("input.bin", "blank.bin", "output.bin"))
    inp.write_bytes(struct.pack(f"<{len(values)}I", *values))
    blank.write_bytes(bytes(len(expected)))
    device = None

    def run(module):
        nonlocal device
        cmd = [args.runner.resolve(), module, "main", str(args.groups), "1", "1",
               "--iters", str(args.iters), "--warmup", "2", "--buf", inp, "--buf", blank,
               "--dump", f"1:{dump}"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
        if proc.returncode:
            raise RuntimeError(proc.stderr + proc.stdout)
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        if device is None:
            device = result["device"]
        if result["device"] != device or dump.read_bytes() != expected:
            raise RuntimeError("device changed or output differs from integer oracle")
        if not result["timing"]["timestamps"] or not result["timing"]["gpu_us"]:
            raise RuntimeError("Vulkan implementation did not provide dispatch timestamps")
        return result["timing"]

    rounds = [[run(module) for module in (a, b, b, a)] for _ in range(args.cycles)]
    ratios = [(a1["gpu_us"] + a2["gpu_us"]) / (b1["gpu_us"] + b2["gpu_us"])
              for a1, b1, b2, a2 in rounds]
    report = {
        "scope": "synthetic read-only Workgroup tile; timestamps on the reported Vulkan implementation",
        "device": device, "groups": args.groups, "local_size": LOCAL,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "lp_num_threads": os.environ.get("LP_NUM_THREADS"), "forwarded_loads": loads, "dead_chains": chains,
        "glslang": subprocess.check_output(["glslangValidator", "--version"], text=True).splitlines()[0],
        "before": {**before, "sha256": sha256(base).hexdigest()},
        "after": {**after, "sha256": sha256(candidate).hexdigest()},
        "oracle_sha256": sha256(expected).hexdigest(), "order": "ABBA",
        "paired_median_speedup": median(ratios), "paired_speedups": ratios, "rounds": rounds,
    }
    (out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"SPIR-V function ops {before['function_ops']} → {after['function_ops']}; "
          f"loads {before['loads']} → {after['loads']}; {before['barriers']} barriers unchanged; "
          f"{args.groups * LOCAL} lanes exact; {median(ratios):.3f}× paired median "
          f"({sum(x > 1 for x in ratios)}/{args.cycles})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runner", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--groups", type=int, default=128)
    p.add_argument("--iters", type=int, default=24)
    p.add_argument("--cycles", type=int, default=9)
    args = p.parse_args()
    if min(args.groups, args.iters, args.cycles) < 1:
        p.error("groups, iters and cycles must all be positive")
    bench(args)


if __name__ == "__main__":
    main()
