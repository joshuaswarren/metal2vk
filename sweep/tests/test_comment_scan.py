"""Offset parity, matched source-scan timings, and generated-code identity."""

import argparse
import itertools
import json
import os
import random
import re
import runpy
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sweep"))
import m2v_sweep as sweep

CORPUS = ROOT / "sweep" / "mlx-batch"
SWIGLU = CORPUS / "vlmb" / "nemotron_small_row_swiglu.metal"


def reference(src):
    """Character-at-a-time scanner from the baseline, kept as an oracle."""
    out = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            out.append(src[i:j + 1])
            i = j + 1
        elif src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("".join(ch if ch == "\n" else " " for ch in src[i:j]))
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def corpus():
    return [p.read_text(encoding="utf-8") for p in sorted(CORPUS.rglob("*.metal"))]


def abba(base, candidate, rounds):
    samples = []
    for _ in range(rounds):
        cycle = []
        for fn in (base, candidate, candidate, base):
            start = time.perf_counter_ns()
            fn()
            cycle.append((time.perf_counter_ns() - start) / 1e6)
        samples.append(cycle)
    return {
        "abba_ms": samples,
        "base_median_ms": statistics.median(t for a, _, _, d in samples for t in (a, d)),
        "candidate_median_ms": statistics.median(t for _, b, c, _ in samples for t in (b, c)),
        "paired_speedup": statistics.median((a + d) / (b + c) for a, b, c, d in samples),
    }


class SourceParity(unittest.TestCase):
    def test_offsets_quotes_and_line_boundaries(self):
        src = "δ/*x\r\ny\t*/x//end\r\n" + r'''"//" '\'' "\"/* */"''' + "//é"
        self.assertEqual(sweep.blank_comments(src), reference(src))
        self.assertEqual(sweep.blank_comments("a/*x\ny*/b"), "a   \n   b")
        for s in ('"unfinished // keep \\', "'unfinished /* keep", "//é", "/*/"):
            with self.subTest(s=s):
                self.assertEqual(sweep.blank_comments(s), reference(s))

    def test_exhaustive_short_delimiters_and_random_mixes(self):
        alphabet = "/*'\"\\\nx"
        for n in range(6):
            for chars in itertools.product(alphabet, repeat=n):
                s = "".join(chars)
                self.assertEqual(sweep.blank_comments(s), reference(s), repr(s))
        rng = random.Random(273)
        for _ in range(500):
            s = "".join(rng.choices(alphabet + "é\r<b >", k=rng.randrange(12, 200)))
            self.assertEqual(sweep.blank_comments(s), reference(s), repr(s))

    def test_captured_mlx_sources_and_entry_offsets(self):
        sources = corpus()
        self.assertGreater(len(sources), 100)
        for i, src in enumerate(sources):
            got, expected = sweep.blank_comments(src), reference(src)
            self.assertEqual(got, expected, i)
            self.assertEqual(sweep.find_entries(got), sweep.find_entries(expected), i)


@unittest.skipUnless(os.environ.get("M2V_REQUIRE_E2E"), "requires the sweep gate's LLVM and clspv")
class CompilerParity(unittest.TestCase):
    def test_swiglu_llvm_and_spirv_match(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / SWIGLU.name
            src.write_bytes(SWIGLU.read_bytes())
            work = Path(td) / "compile"
            opt = os.environ["OPT"]
            val = os.environ["SPIRV_VAL"]
            dis = os.environ["SPIRV_DIS"]

            def compile_one(scanner):
                shutil.rmtree(work, ignore_errors=True)
                with mock.patch.object(sweep, "blank_comments", scanner):
                    row, paths = sweep.compile_entry(src, outdir=work, setname="cases")
                self.assertEqual(row["val"], "ok", row)
                return paths

            scanner = sweep.blank_comments
            outputs = []
            for fn in (reference, scanner):
                paths = compile_one(fn)
                subprocess.run([opt, "-passes=verify", "-disable-output", paths["ll"]], check=True, timeout=30)
                subprocess.run([val, "--target-env", "vulkan1.3", paths["spv"]], check=True, timeout=30)
                asm = subprocess.check_output([dis, "--no-color", paths["spv"]], text=True, timeout=30)
                ops = Counter(re.findall(r"^\s*(?:%\S+ = )?(Op\w+)\b", asm, re.MULTILINE))
                ir = paths["ll"].read_bytes()
                ir_ops = len(re.findall(rb"^  (?:%\S+ = )?[a-z]+\b", ir, re.MULTILINE))
                self.assertGreater(ir_ops, 0)
                self.assertGreater(ops["OpLoad"], 0)
                outputs.append((ir, paths["spv"].read_bytes(), ir_ops, ops))
            self.assertEqual(outputs[0], outputs[1])
            print(f"Nemotron SwiGLU: {outputs[0][2]} LLVM instructions and "
                  f"{sum(outputs[0][3].values())} SPIR-V instructions: byte-identical in both builds", flush=True)
            result = abba(lambda: compile_one(reference), lambda: compile_one(scanner), rounds=1)
            print(f"Nemotron SwiGLU cold compile ABBA (ms): {result}", flush=True)


def benchmark(base_path, output_path):
    # The workflow puts the exact base module beside its sibling imports.
    old = runpy.run_path(str(base_path))["blank_comments"]
    sources = corpus()
    result = {}
    for name, texts in (("captured MSL", sources), ("comment-blanked MSL", [old(s) for s in sources])):
        expected = [old(s) for s in texts]
        if [sweep.blank_comments(s) for s in texts] != expected:
            raise AssertionError(f"scanner output changed for {name}")
        result[name] = {"files": len(texts), "bytes": sum(len(s.encode()) for s in texts), **abba(
            lambda texts=texts: [old(s) for s in texts],
            lambda texts=texts: [sweep.blank_comments(s) for s in texts], rounds=5,
        )}
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    print("| Input | Files | Bytes | Base median ms | Candidate median ms | Paired speedup |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, r in result.items():
        print(f"| {name} | {r['files']} | {r['bytes']} | {r['base_median_ms']:.2f} | "
              f"{r['candidate_median_ms']:.2f} | {r['paired_speedup']:.2f}x |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True, help="exact base m2v_sweep.py")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmark(args.benchmark, args.output)
