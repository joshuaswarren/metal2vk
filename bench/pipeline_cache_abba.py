#!/usr/bin/env python3
"""Matched ABBA benchmark comparing baseline vs candidate m2v-host pipeline caching."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess


METRICS = ("repeated_create_us", "cross_queue_tg_us", "dup_handle_encode_us", "distinct_create_us")


def run_arm(binary, fixture, repeats, distinct_n, queues_n):
    cmd = [str(binary), str(fixture), str(repeats), str(distinct_n), str(queues_n)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"{binary} failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"{binary} produced empty stdout:\n{proc.stderr}")
    return json.loads(lines[-1])


def summarize(rounds, metric):
    a_vals = [arm[metric] for r in rounds for arm in (r[0], r[3])]
    b_vals = [arm[metric] for r in rounds for arm in (r[1], r[2])]
    paired = [(a1[metric] + a2[metric]) / (b1[metric] + b2[metric]) for a1, b1, b2, a2 in rounds]
    return {
        "baseline_median_us": median(a_vals),
        "candidate_median_us": median(b_vals),
        "paired_median_speedup": median(paired),
        "paired_speedups": paired,
        "faster_pairs": sum(x > 1.0 for x in paired),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True, help="Baseline pipeline_cache_bench binary")
    p.add_argument("--candidate", type=Path, required=True, help="Candidate pipeline_cache_bench binary")
    p.add_argument("--fixture", type=Path, required=True, help="Path to vary_add.m2vlib")
    p.add_argument("--out", type=Path, required=True, help="Output receipt JSON path")
    p.add_argument("--repeats", type=int, default=32)
    p.add_argument("--distinct", type=int, default=24)
    p.add_argument("--queues", type=int, default=4)
    p.add_argument("--cycles", type=int, default=9)
    p.add_argument("--baseline-sha", default="")
    p.add_argument("--candidate-sha", default="")
    args = p.parse_args()
    if min(args.repeats, args.distinct, args.queues, args.cycles) < 1:
        p.error("repeats, distinct, queues and cycles must all be positive")

    # Warmup once per binary outside timed ABBA rounds.
    warm_a = run_arm(args.baseline, args.fixture, args.repeats, args.distinct, args.queues)
    warm_b = run_arm(args.candidate, args.fixture, args.repeats, args.distinct, args.queues)
    if warm_a["device"] != warm_b["device"]:
        raise RuntimeError(f"device mismatch: {warm_a['device']} vs {warm_b['device']}")
    if warm_a["output_fnv1a"] != warm_b["output_fnv1a"]:
        raise RuntimeError(
            f"GPU output digest mismatch: baseline={warm_a['output_fnv1a']} candidate={warm_b['output_fnv1a']}"
        )
    device = warm_a["device"]
    digest = warm_a["output_fnv1a"]

    rounds = []
    for _ in range(args.cycles):
        arms = [
            run_arm(binary, args.fixture, args.repeats, args.distinct, args.queues)
            for binary in (args.baseline, args.candidate, args.candidate, args.baseline)
        ]
        for arm in arms:
            if arm["device"] != device or arm["output_fnv1a"] != digest:
                raise RuntimeError(f"parity or device drift during ABBA: {arm}")
        rounds.append(arms)

    metrics = {m: summarize(rounds, m) for m in METRICS}
    report = {
        "scope": "m2v-host pipeline cache on reported Vulkan device (matched fresh-process ABBA)",
        "device": device,
        "baseline_sha": args.baseline_sha,
        "candidate_sha": args.candidate_sha,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "lp_num_threads": os.environ.get("LP_NUM_THREADS"),
        "repeats": args.repeats,
        "distinct_n": args.distinct,
        "queues_n": args.queues,
        "cycles": args.cycles,
        "order": "ABBA",
        "output_fnv1a": digest,
        "metrics": metrics,
        "rounds": rounds,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Device: {device} | output_fnv1a: {digest} | {args.cycles} ABBA cycles")
    for m in METRICS:
        s = metrics[m]
        print(
            f"  {m:22s}: {s['baseline_median_us']:9.2f} us -> {s['candidate_median_us']:8.2f} us  "
            f"({s['paired_median_speedup']:7.2f}x paired median, {s['faster_pairs']}/{args.cycles} faster)"
        )


if __name__ == "__main__":
    main()
