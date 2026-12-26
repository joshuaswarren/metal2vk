#!/usr/bin/env python3
"""Time the exact same 32x32 transpose before/after Workgroup row padding."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sweep"))
from spv_coherent import instructions
from spv_strided_tile import pad


def build(source, spv):
    subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.3", source, "-o", spv], check=True)
    subprocess.run(["spirv-opt", "--ssa-rewrite", "--eliminate-local-single-store",
                    "--eliminate-dead-code-aggressive", spv, "-o", spv], check=True)


def counts(raw):
    ops = list(instructions(struct.unpack(f"<{len(raw)//4}I", raw)))
    start = next(k for k, (_, op, _) in enumerate(ops) if op == 54)
    freq = Counter(op for _, op, _ in ops[start:])
    return dict(sha256=sha256(raw).hexdigest(), module_ops=len(ops), function_ops=sum(freq.values()),
                iadd=freq[128], imul=freq[132], loads=freq[61], stores=freq[62], barriers=freq[224])


def oracle(data):
    src = memoryview(data).cast("I")
    return b"".join(struct.pack("<I", src[base + x * 32 + y]) for base in range(0, len(src), 1024)
                    for y in range(32) for x in range(32))


def run(runner, spv, groups, iters, inp, blank, dump):
    stdout = subprocess.check_output([runner.resolve(), spv, "main", str(groups), "1", "1",
                                     "--iters", str(iters), "--warmup", "3", "--buf", inp, "--buf", blank,
                                     "--dump", f"1:{dump}"], text=True, timeout=60)
    result = json.loads(stdout.splitlines()[-1])
    timing = result["timing"]
    if not timing["timestamps"] or not timing["gpu_us"]:
        raise RuntimeError("Vulkan device did not provide dispatch timestamps")
    return result["device"], timing["gpu_us"]


def measure(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    before, after, inp, blank, dump = (out / n for n in ("before.spv", "after.spv", "in.bin", "blank.bin", "out.bin"))
    build(ROOT / "bench/strided_tile.comp", before)
    raw = before.read_bytes()
    padded, changed = pad(raw)
    assert changed == 1
    after.write_bytes(padded)
    for shader in (before, after):
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", shader], check=True)
        subprocess.run(["spirv-dis", shader, "-o", shader.with_suffix(".spvasm")], check=True)
    data = Random(4940).randbytes(args.groups * 4096)
    expected = oracle(data)
    inp.write_bytes(data)
    blank.write_bytes(bytes(len(data)))
    rounds, device = [], None
    for _ in range(args.cycles):
        cycle = []
        for shader in (before, after, after, before):
            reported, us = run(args.runner, shader, args.groups, args.iters, inp, blank, dump)
            device = reported if device is None else device
            assert device == reported and dump.read_bytes() == expected, "device changed or transpose failed"
            cycle.append(us / args.iters)
        rounds.append(cycle)
    report = dict(device=device, groups=args.groups, iters=args.iters, local_size=[32, 8, 1],
                  oracle_sha256=sha256(expected).hexdigest(), before=counts(raw), after=counts(padded),
                  order="ABBA", gpu_us_per_dispatch=rounds,
                  median_before_us=median(t for r in rounds for t in (r[0], r[3])),
                  median_after_us=median(t for r in rounds for t in r[1:3]),
                  paired_median_speedup=median((a+d)/(b+c) for a,b,c,d in rounds))
    (out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{device}: {report['median_before_us']:.3f} → {report['median_after_us']:.3f} µs/dispatch; "
          f"{report['paired_median_speedup']:.3f}× paired median; bit-exact")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runner", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--groups", type=int, default=512)
    p.add_argument("--iters", type=int, default=32)
    p.add_argument("--cycles", type=int, default=9)
    a = p.parse_args()
    if min(a.groups, a.iters, a.cycles) < 1:
        p.error("groups, iters and cycles must be positive")
    measure(a)
