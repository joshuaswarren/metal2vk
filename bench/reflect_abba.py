#!/usr/bin/env python3
"""Matched CLI reflection benchmark over the same validated SPIR-V modules.

python3 bench/reflect_abba.py BASE_REV OUT.json MODULE.spv [MODULE.spv ...]
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def child_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("receipt", type=Path)
    parser.add_argument("modules", nargs="+", type=Path)
    parser.add_argument("--cycles", type=int, default=9)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.cycles < 1 or args.repeats < 1:
        parser.error("need at least one cycle and repeat")
    base = subprocess.check_output(["git", "rev-parse", args.base], cwd=ROOT, text=True).strip()
    before = subprocess.check_output(["git", "show", f"{base}:m2v-reflect.py"], cwd=ROOT)
    after = (ROOT / "m2v-reflect.py").read_bytes()
    env = {key: value for key, value in os.environ.items() if key != "SPIRV_DIS"}
    modules = sorted(p.resolve(strict=True) for p in args.modules)

    with tempfile.TemporaryDirectory() as tmp:
        old = Path(tmp) / "a" / "m2v-reflect.py"
        new = Path(tmp) / "b" / "m2v-reflect.py"
        for path, source in ((old, before), (new, after)):
            path.parent.mkdir()
            path.write_bytes(source)

        def run(script, module):
            return subprocess.check_output([sys.executable, script, module], env=env)

        expected = {}
        for module in modules:
            subprocess.run(["spirv-val", "--target-env", "vulkan1.3", module], check=True)
            expected[module] = run(old, module)
            if run(new, module) != expected[module]:
                raise RuntimeError(f"reflection changed for {module}")
            if not json.loads(expected[module])["kernels"]:
                raise RuntimeError(f"no reflected kernels: {module}")

        def block(script):
            wall, cpu = time.perf_counter(), child_seconds()
            outputs = [run(script, module) for _ in range(args.repeats) for module in modules]
            elapsed = {"wall_ms": 1000 * (time.perf_counter() - wall),
                       "cpu_ms": 1000 * (child_seconds() - cpu)}
            if outputs != [expected[m] for m in modules] * args.repeats:
                raise RuntimeError(f"reflection changed during timing ({script})")
            return elapsed

        rounds = [[block(script) for script in (old, new, new, old)] for _ in range(args.cycles)]

    summary = {}
    for metric in ("wall_ms", "cpu_ms"):
        a = [(r[0][metric] + r[3][metric]) / 2 for r in rounds]
        b = [(r[1][metric] + r[2][metric]) / 2 for r in rounds]
        pairs = [x / y for x, y in zip(a, b)]
        summary[metric] = {"a_median_ms": median(a), "b_median_ms": median(b),
                           "paired_median_speedup": median(pairs),
                           "cycles_b_faster": sum(x > 1 for x in pairs)}
    receipt = {
        "base": base, "before_sha256": sha(before), "after_sha256": sha(after),
        "platform": platform.platform(), "python": sys.version.split()[0],
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "input": [{"file": p.name, "bytes": p.stat().st_size, "sha256": sha(p.read_bytes()),
                   "kernels": len(json.loads(expected[p])["kernels"])} for p in modules],
        "order": "ABBA", "repeats_per_block": args.repeats,
        "rounds": rounds, "byte_identical_json": True, "summary": summary,
    }
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
