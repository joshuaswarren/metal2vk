#!/usr/bin/env python3
"""cases/h1_scan.metal, the 1-bit Hadamard scan, checked two ways:

  Shim       the kernel compiled for this machine and run on real sign codes. The scores must equal the inner products of the
             +1/-1 vectors, computed here without a popcount, and the shortlist must contain each query's best row.
  FrontDoor  tools/m2v-compile on the .metal source gives a spirv-val clean module with a vector and a scalar OpBitCount.
             Needs CLANG, OPT and CLSPV.

None of this is a GPU run. A missing tool skips its layer, or fails it when M2V_REQUIRE_E2E is set.
"""
import os
import pathlib
import random
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CASE = ROOT / "cases" / "h1_scan.metal"
sys.path.insert(0, str(HERE))
import test_coopmat_epilogue as harness  # noqa: E402

DRIVER = r"""
#include <cstdio>
#include <cstdlib>
typedef unsigned uint;
typedef uint uint2 __attribute__((vector_size(8)));
typedef uint uint4 __attribute__((vector_size(16)));
uint popcount(uint x) { return __builtin_popcount(x); }
uint4 popcount(uint4 x) { return uint4{popcount(x[0]), popcount(x[1]), popcount(x[2]), popcount(x[3])}; }
struct H1Scan { uint rows, words; };
extern "C" void h1_scan(const uint* codes, const uint* queries, int* scores, const H1Scan* p, uint2 tid);
int main(int, char** argv) {
  static uint codes[1 << 16], queries[1 << 12];
  static int scores[1 << 16];
  const uint rows = atoi(argv[1]), words = atoi(argv[2]), n = atoi(argv[3]);
  if (fread(codes, 4, rows * words, stdin) != rows * words || fread(queries, 4, n * words, stdin) != n * words) return 2;
  const H1Scan p = {rows, words};
  for (uint i = 0; i < rows * n + 3; i++) scores[i] = 12345;
  for (uint q = 0; q < n; q++)
    for (uint r = 0; r < rows + (q + 1 == n ? 3 : 0); r++) h1_scan(codes, queries, scores, &p, uint2{r, q});
  for (uint i = 0; i < rows * n + 3; i++) printf("%d\n", scores[i]);
}
"""


def hadamard(v):
    """The unnormalized Walsh-Hadamard transform; len(v) is a power of two."""
    v, h = list(v), 1
    while h < len(v):
        for i in range(0, len(v), 2 * h):
            for j in range(i, i + h):
                v[j], v[j + h] = v[j] + v[j + h], v[j] - v[j + h]
        h *= 2
    return v


def signs(v):
    return [-1 if x < 0 else 1 for x in v]


def pack(s):
    """One bit per dimension, set for -1; bit d % 32 of word d / 32."""
    return [sum((s[w + b] < 0) << b for b in range(32)) for w in range(0, len(s), 32)]


class Shim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.exe = harness.build_shim(pathlib.Path(cls.dir.name), CASE.read_text(), DRIVER)["emulated"]

    def scan(self, rows, queries):
        words = len(rows[0]) // 32
        raw = b"".join(struct.pack(f"<{words}I", *pack(s)) for s in rows + queries)
        r = subprocess.run([str(self.exe), str(len(rows)), str(words), str(len(queries))], input=raw, capture_output=True,
                           timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = [int(x) for x in r.stdout.split()]
        # threads past the last row write nothing
        self.assertEqual(out[-3:], [12345] * 3)
        return [out[i:i + len(rows)] for i in range(0, len(rows) * len(queries), len(rows))]

    def test_scores_are_the_sign_inner_products(self):
        rng = random.Random(1)
        for dims in (32, 96, 128, 160, 256, 2048):  # word counts with and without a tail after the uint4 loop
            with self.subTest(dims=dims):
                rows = [[rng.choice((-1, 1)) for _ in range(dims)] for _ in range(21)]
                queries = [[rng.choice((-1, 1)) for _ in range(dims)] for _ in range(3)]
                queries[0] = rows[4]                 # identical: +dims
                queries[1] = [-x for x in rows[7]]   # opposite: -dims
                want = [[sum(x * y for x, y in zip(row, q)) for row in rows] for q in queries]
                got = self.scan(rows, queries)
                self.assertEqual(got, want)
                self.assertEqual((got[0][4], got[1][7]), (dims, -dims))

    def test_hadamard_codes_shortlist_the_best_row(self):
        # Rows with nearly all their weight in a few dimensions, where the signs of the unrotated vectors say little
        rng = random.Random(2)
        dims = 512
        rows = []
        for _ in range(200):
            row = [rng.gauss(0, 0.05) for _ in range(dims)]
            for d in rng.sample(range(dims), 6):
                row[d] += rng.choice((-1, 1)) * rng.uniform(2, 3)
            rows.append(row)
        picks = [3, 77, 150, 199]
        queries = [[x + rng.gauss(0, 0.1) for x in rows[i]] for i in picks]
        exact = [max(range(len(rows)), key=lambda r: sum(x * y for x, y in zip(rows[r], q))) for q in queries]
        self.assertEqual(exact, picks)
        for scores, best in zip(self.scan([signs(hadamard(r)) for r in rows], [signs(hadamard(q)) for q in queries]), exact):
            shortlist = sorted(range(len(rows)), key=lambda r: -scores[r])[:8]
            self.assertIn(best, shortlist)


class FrontDoor(unittest.TestCase):
    def test_m2v_compile_gives_a_valid_module(self):
        clang, opt, clspv = (harness.tool(*t) for t in (("CLANG", "clang"), ("OPT", "opt"), ("CLSPV", "clspv")))
        val, dis = harness.tool("SPIRV_VAL", "spirv-val"), harness.tool("SPIRV_DIS", "spirv-dis")
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, CLANG=clang, OPT=opt, CLSPV=clspv,
                       PATH=os.pathsep.join([str(pathlib.Path(val).parent), os.environ["PATH"]]))
            r = subprocess.run([sys.executable, str(ROOT / "tools/m2v-compile"), "--msl", str(CASE), "--out", td,
                                "--cache", str(pathlib.Path(td) / "cache")], env=env, capture_output=True, text=True, timeout=600)
            spv = pathlib.Path(td) / "h1_scan.spv"
            self.assertTrue(spv.exists(), r.stdout + r.stderr)
            r = subprocess.run([val, "--target-env", "vulkan1.3", str(spv)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            text = subprocess.run([dis, "--no-color", str(spv)], capture_output=True, text=True, check=True).stdout
        self.assertRegex(text, r'OpEntryPoint GLCompute %\S+ "h1_scan"')
        self.assertRegex(text, r"OpBitCount %v4uint ")
        self.assertRegex(text, r"OpBitCount %uint ")


if __name__ == "__main__":
    unittest.main()
