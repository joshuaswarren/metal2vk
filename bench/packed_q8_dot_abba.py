#!/usr/bin/env python3
"""Vulkan A/B for a block-scaled, signed Q8 × Q8 matrix-vector product."""
import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import median
from struct import pack, pack_into, unpack_from

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sweep"))
from spv_packed_q8_dot import rewrite

LOCAL = 64
QK = 32
WORDS = QK // 4


def shader(rows, blocks, extract):
    # Coalesce rows at each packed K position. The two scale loads and FP32
    # accumulation around each 32-element integer dot are identical in A/B.
    lines = [f"""#version 450
layout(local_size_x = {LOCAL}) in;
layout(std430, binding = 0) readonly buffer Matrix {{ uint w[]; }};
layout(std430, binding = 1) readonly buffer Vector {{ uint x[]; }};
layout(std430, binding = 2) writeonly buffer Output {{ float y[]; }};
void main() {{
    uint row = gl_GlobalInvocationID.x;
    float sum = 0.0;
    for (uint block = 0; block < {blocks}u; ++block) {{
        uint src = block * {WORDS + 1}u;
        uint mat = src * {rows}u + row;
        int acc = 0;"""]
    def lane_expr(var, lane):
        if extract == "bitfield":
            return f"bitfieldExtract({var}, {lane}, 8)"
        return f"(({var} << {24 - lane}) >> 24)" if lane != 24 else f"({var} >> 24)"

    for word in range(WORDS):
        lines.append(f"        int a{word} = int(w[mat + {word * rows}u]);")
        lines.append(f"        int b{word} = int(x[src + {word}u]);")
        terms = [f"({lane_expr(f'a{word}', lane)} * {lane_expr(f'b{word}', lane)})"
                 for lane in (0, 8, 16, 24)]
        lines.append(f"        int dot{word} = " + " + ".join(terms) + ";")
        lines.append(f"        acc += dot{word};")
    lines += [(f"        float scale = uintBitsToFloat(x[src + {WORDS}u]) * "
               f"uintBitsToFloat(w[mat + {WORDS * rows}u]);"),
              "        sum += float(acc) * scale;", "    }", "    y[row] = sum;", "}"]
    return "\n".join(lines) + "\n"


def inputs(rows, blocks):
    rng = Random(3208)
    matrix = bytearray(rows * blocks * (QK + 4))
    vector = bytearray(blocks * (QK + 4))
    sums = [0] * rows
    for block in range(blocks):
        # A mixed extreme-value block plus seeded full-range signed inputs.
        raw_x = (b"\x80\x7f\xff\x00\x01\x81\x40\xc0" * 4
                 if block == 0 else rng.randbytes(QK))
        x = unpack_from(f"<{QK}b", raw_x)
        sx = 1 << rng.randrange(3)
        origin = block * (QK + 4)
        vector[origin:origin + QK] = raw_x
        pack_into("<f", vector, origin + QK, sx / 256)
        for row in range(rows):
            raw_w = rng.randbytes(QK)
            sw = 1 << rng.randrange(3)
            w = unpack_from(f"<{QK}b", raw_w)
            sums[row] += sum(a * b for a, b in zip(x, w)) * sx * sw
            start = origin * rows + row * 4
            for word in range(WORDS):
                pos = start + word * rows * 4
                matrix[pos:pos + 4] = raw_w[word * 4:word * 4 + 4]
            pack_into("<f", matrix, start + QK * rows, sw / 256)
    # Integer numerators of dyadic FP32 values; compare raw FP32 bytes.
    expected = pack(f"<{rows}f", *(n / 65536 for n in sums))
    return matrix, vector, expected


def run(*cmd):
    result = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{cmd[0]} exited {result.returncode}: {result.stderr or result.stdout}")
    return result.stdout


def function_histogram(path):
    text = run("spirv-dis", str(path))
    body = text[text.index(" = OpFunction "):]
    return Counter(line.split(" = ")[-1].split()[0] for line in body.splitlines() if line.strip())


def bench(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source, a, b = (out / name for name in ("q8.comp", "base.spv", "packed.spv"))
    source.write_text(shader(args.rows, args.blocks, args.extract), encoding="utf-8")
    run("glslangValidator", "-V", "--target-env", "vulkan1.3", "-Os", str(source), "-o", str(a))
    b.write_bytes(a.read_bytes())
    folds = rewrite(b)["packed_q8_dots"]
    for spv in (a, b):
        run("spirv-val", "--target-env", "vulkan1.3", str(spv))
    before, after = map(function_histogram, (a, b))
    extract_op = "OpBitFieldSExtract" if args.extract == "bitfield" else "OpShiftRightArithmetic"
    if (folds != WORDS or after["OpSDot"] != WORDS
            or before[extract_op] - after[extract_op] != 8 * WORDS):
        raise RuntimeError(f"expected {WORDS} packed dots replacing eight signed extracts each: {before} -> {after}")

    matrix, vector, expected = inputs(args.rows, args.blocks)
    input_paths = [out / name for name in ("w.bin", "x.bin", "y.bin")]
    # Nonzero, non-finite poison detects unwritten output rows.
    for path, data in zip(input_paths, (matrix, vector, pack("<I", 0x7FC00000) * args.rows)):
        path.write_bytes(data)
    del matrix, vector
    dump = out / "dump.bin"
    device = None

    def measure(spv):
        nonlocal device
        cmd = [str(args.runner.resolve()), str(spv), "main", str(args.rows // LOCAL), "1", "1",
               "--iters", str(args.iters), "--warmup", str(args.warmup), "--dump", f"2:{dump}"]
        for path in input_paths:
            cmd += ["--buf", str(path)]
        result = json.loads(run(*cmd).splitlines()[-1])
        if device is None:
            device = result["device"]
        if result["device"] != device or dump.read_bytes() != expected:
            raise RuntimeError(f"{spv.name}: device changed or output did not match the signed Q8 oracle")
        elapsed = result["timing"]["gpu_us"]
        if not elapsed or elapsed < 0:
            raise RuntimeError("Vulkan timestamp measurements are required")
        return elapsed / args.iters

    rounds = [[measure(spv) for spv in (a, b, b, a)] for _ in range(args.cycles)]
    base_us = [median((r[0], r[3])) for r in rounds]
    packed_us = [median((r[1], r[2])) for r in rounds]
    report = {
        "device": device, "rows": args.rows, "columns": args.blocks * QK, "extract": args.extract,
        "before_function_ops": before.total(), "after_function_ops": after.total(),
        "before_opcodes": dict(before), "after_opcodes": dict(after), "packed_q8_dots": folds,
        "module_sha256": {spv.name: sha256(spv.read_bytes()).hexdigest() for spv in (a, b)},
        "oracle_output_sha256": sha256(expected).hexdigest(), "bit_exact_rows_per_sample": args.rows,
        "iters": args.iters, "warmup_submits": args.warmup, "order": "ABBA",
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "lp_num_threads": os.environ.get("LP_NUM_THREADS"),
        "before_us_per_dispatch": median(base_us), "after_us_per_dispatch": median(packed_us),
        "paired_median_speedup": median(old / new for old, new in zip(base_us, packed_us)),
        "rounds_us_per_dispatch": rounds,
    }
    (out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{args.rows}×{args.blocks * QK}: {before.total()} → {after.total()} SPIR-V function ops; "
          f"{median(base_us):.3f} → {median(packed_us):.3f} µs; "
          f"{report['paired_median_speedup']:.3f}× paired median; all rows bit-exact")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--blocks", type=int, default=64)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--cycles", type=int, default=7)
    parser.add_argument("--extract", choices=("bitfield", "shift"), default="bitfield")
    args = parser.parse_args()
    if args.rows < LOCAL or args.rows % LOCAL or min(args.blocks, args.iters, args.warmup, args.cycles) < 1:
        parser.error(f"rows must be a positive multiple of {LOCAL}; other counts must be positive")
    bench(args)


if __name__ == "__main__":
    main()
