#!/usr/bin/env python3
"""Run matched A/B/B/A cycles on two release gpu_command_table test executables.

Build the same test source in both trees with:
  cargo test --manifest-path host/Cargo.toml --locked --release -p mtl-rs \
      --test gpu_command_table --no-run
Run on a quiet, pinned CPU with the same Vulkan ICD for both arms.
"""

import argparse
import json
import os
import platform
import subprocess
from hashlib import sha256
from pathlib import Path
from statistics import median


METRICS = ("flush_us", "encode_us", "complete_us")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--base-rev", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=9)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles must be positive")

    root = Path(__file__).resolve().parents[1]
    fixture = root / "host/compat/mtl-rs/tests"
    env = os.environ.copy()
    for name in ("M2V_VALIDATION", "M2V_KERNEL_TRACE", "M2V_POLICY_FILE"):
        env.pop(name, None)
    binaries = {"A": args.baseline.resolve(), "B": args.candidate.resolve()}
    config = None

    def run(arm):
        nonlocal config
        proc = subprocess.run(
            [binaries[arm], "--ignored", "--exact", "table_replay_bench", "--nocapture"],
            env=env, capture_output=True, text=True, timeout=60, check=False,
        )
        if proc.returncode:
            raise RuntimeError(proc.stdout + proc.stderr)
        rows = [line.split("\t") for line in proc.stdout.splitlines()]
        settings, = [row[1:] for row in rows if row[0] == "config"]
        if config is None:
            config = settings
        if settings != config:
            raise RuntimeError(f"configuration changed: {config!r} vs {settings!r}")
        results = {row[1]: list(map(float, row[2:])) for row in rows if row[0] == "sample"}
        if set(results) != {"2", "24"} or any(len(row) != len(METRICS) for row in results.values()):
            raise RuntimeError(proc.stdout)
        return results

    run("A")
    run("B")
    cycles = [[run(arm) for arm in "ABBA"] for _ in range(args.cycles)]
    stats = {}
    for slots in ("2", "24"):
        stats[slots] = {}
        for i, metric in enumerate(METRICS):
            a, b = zip(*[(median([a1[slots][i], a2[slots][i]]), median([b1[slots][i], b2[slots][i]]))
                         for a1, b1, b2, a2 in cycles])
            ratios = [x / y for x, y in zip(a, b)]
            stats[slots][metric] = {
                "baseline_median": median(a), "candidate_median": median(b),
                "paired_median_speedup": round(median(ratios), 4),
                "cycles_faster": sum(x > 1 for x in ratios),
            }
            print(f"{slots} slots {metric}: {median(a):.3f} → {median(b):.3f}, "
                  f"{median(ratios):.3f}x ({sum(x > 1 for x in ratios)}/{len(ratios)})")
    device, dispatches, samples, warmup = config
    report = {
        "scope": "Metal 4 shim command-buffer recording on Vulkan; output checked against CPU oracle each sample",
        "base_rev": args.base_rev,
        "test_source_sha256": sha256((fixture / "gpu_command_table.rs").read_bytes()).hexdigest(),
        "exe_sha256": {arm: sha256(exe.read_bytes()).hexdigest() for arm, exe in binaries.items()},
        "device": device, "platform": platform.platform(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "environment": {k: env.get(k) for k in ("VK_ICD_FILENAMES", "LP_NUM_THREADS", "M2V_NO_PUSH_DESCRIPTOR")},
        "dispatches_per_command_buffer": int(dispatches), "buffers_per_workload": int(samples),
        "warmup_buffers_per_workload": int(warmup), "order": "ABBA", "stats": stats,
        "sample_field_order": METRICS,
        "cycles": cycles,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
