#!/usr/bin/env python3
"""cases/simd_vote.metal, the SIMD-group votes (simd_any, simd_all, simd_ballot, simd_active_threads_mask, simd_is_first and
simd_vote), checked two ways:

  Shim       the kernel compiled for this machine and run with one thread per lane. A vote is a meeting of the lanes that
             are still running, so a lane that returned early is inactive, as on a GPU. Every word the kernel writes must
             equal the reference, the sum included: the test values add up exactly in any order.
             NegativeControl runs the lanes one after another instead, each alone in its simdgroup, and the same
             comparison has to fail: a lowering that votes per thread does not pass.
  FrontDoor  tools/m2v-compile on the .metal source gives a spirv-val clean module in which each vote is its subgroup
             instruction. Needs CLANG, OPT and CLSPV.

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
CASE = ROOT / "cases" / "simd_vote.metal"
sys.path.insert(0, str(HERE))
import test_coopmat_epilogue as harness  # noqa: E402

DRIVER = r"""
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>
typedef unsigned uint;
typedef uint uint4 __attribute__((vector_size(16)));
struct VoteArgs { uint rows, first, cols; };
struct VoteRow { uint word[9]; };
extern "C" void simd_vote_rows(const float* x, VoteRow* out, const VoteArgs* p, uint tg, uint sgs, uint sg, uint lane);

// A simdgroup is one thread per lane. A vote or a reduction is a meeting: a lane leaves its operand and waits until every
// lane that is still running has left one too. A lane that has returned is inactive, and nobody waits for it.
enum Op { ANY, ALL, BALLOT, ELECT, ADD };
static uint size;
static thread_local uint lane;
static std::mutex m;
static std::condition_variable cv;
static uint running, waiting, meetings;
static struct { bool here; Op op; int pred; float value; } seat[64];
static struct Result { unsigned long long ballot, active; uint first; float sum; } result;

// with m held, once every running lane has a seat
static void conclude() {
  result = Result{0, 0, 64, 0.0f};
  for (uint l = 0; l < size; l++) {
    if (!seat[l].here) continue;
    if (result.active && seat[l].op != seat[result.first].op) {
      std::fputs("the lanes of a simdgroup are at different operations\n", stderr);
      std::exit(3);
    }
    if (!result.active) result.first = l;
    result.sum = result.active ? result.sum + seat[l].value : seat[l].value;
    result.active |= 1ull << l;
    if (seat[l].pred) result.ballot |= 1ull << l;
    seat[l].here = false;
  }
  waiting = 0;
  meetings++;
  cv.notify_all();
}

static Result meet(Op op, int pred, float value) {
  std::unique_lock<std::mutex> lock(m);
  seat[lane] = {true, op, pred, value};
  const uint mine = meetings;
  if (++waiting == running) conclude();
  else cv.wait(lock, [&] { return meetings != mine; });
  return result;
}

int sub_group_any(int pred) { return meet(ANY, pred, 0).ballot != 0; }
int sub_group_all(int pred) { const Result r = meet(ALL, pred, 0); return r.ballot == r.active; }
int sub_group_elect() { return meet(ELECT, 0, 0).first == lane; }
uint4 sub_group_ballot(int pred) {
  const unsigned long long b = meet(BALLOT, pred, 0).ballot;
  return uint4{(uint)b, (uint)(b >> 32), 0, 0};
}
float sub_group_reduce_add(float value) { return meet(ADD, 0, value).sum; }
uint get_max_sub_group_size() { return size; }

int main(int, char** argv) {
  const VoteArgs p = {(uint)atoi(argv[1]), (uint)atoi(argv[2]), (uint)atoi(argv[3])};
  size = atoi(argv[4]);
  const bool alone = atoi(argv[5]);
  std::vector<float> x(p.rows * p.cols);
  if (fread(x.data(), 4, x.size(), stdin) != x.size()) return 2;
  std::vector<VoteRow> out(p.rows + 1);
  for (VoteRow& r : out) for (uint& w : r.word) w = 0xDEADBEEFu;
  const auto run = [&](uint row, uint l) {
    lane = l;
    simd_vote_rows(x.data(), out.data(), &p, row, 1, 0, l);
    std::lock_guard<std::mutex> lock(m);
    if (--running && waiting == running) conclude();
  };
  for (uint row = 0; row <= p.rows; row++) {  // one simdgroup past the last row
    if (alone) {
      for (uint l = 0; l < size; l++) { running = 1; run(row, l); }
      continue;
    }
    running = size;
    std::vector<std::thread> lanes;
    for (uint l = 0; l < size; l++) lanes.emplace_back(run, row, l);
    for (std::thread& t : lanes) t.join();
  }
  for (const VoteRow& r : out) {
    for (uint w : r.word) printf("%08x ", w);
    printf("\n");
  }
}
"""

QNAN = 0x7FC00000


def bits(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


def value(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


def rows_for(cols, seed):
    """Rows of float bit patterns. The finite values are multiples of 1/8 below 1024, a subnormal or a zero, so a row's sum
    is exact in fp32 in whatever order a reduction adds it."""
    rng = random.Random(seed)

    def mixed():
        return [bits(rng.randrange(-8191, 8192) / 8) for _ in range(cols)]

    def with_at(row, lane, b):
        return row[:lane] + [b] + row[lane + 1:]

    last = cols - 1
    return [
        mixed(),
        mixed(),
        [bits(rng.randrange(1, 8192) / 8) for _ in range(cols)],             # all positive
        [bits(-rng.randrange(1, 8192) / 8) for _ in range(cols)],            # all negative
        with_at([bits(1.0)] * cols, last, bits(-0.125)),                     # one negative vote, in the last lane
        with_at([bits(-0.0), bits(0.0)] * cols, rng.randrange(cols), 1)[:cols],  # zeros of both signs and the smallest subnormal
        with_at(mixed(), rng.randrange(cols), 0x7FC01234),                   # a NaN with a payload
        with_at(mixed(), rng.randrange(cols), 0xFFC00000),                   # a NaN with the sign bit: not a negative vote
        with_at(mixed(), 0, 0x7F800000),                                     # +inf in the first lane
        with_at(mixed(), last, 0xFF800000),                                  # -inf in the last lane: bad and negative
    ]


def reference(row, first, size):
    """The nine words simd_vote_rows writes for one row whose values sit in lanes first, first + 1, ..."""
    vals = [value(b) for b in row]
    bad = any((b & 0x7F800000) == 0x7F800000 for b in row)
    negative = sum(1 << (first + i) for i, v in enumerate(vals) if v < 0)
    active = ((1 << len(row)) - 1) << first
    full = (1 << size) - 1
    total = QNAN
    if not bad:
        assert value(bits(sum(vals))) == sum(vals), "the row's sum is not exact in fp32"
        total = bits(sum(vals))
    return [total, int(bad), int(all(v > 0 for v in vals)),
            negative & 0xFFFFFFFF, negative >> 32, active & 0xFFFFFFFF, active >> 32, first,
            (active == full) | (negative != 0) << 1 | (negative == full) << 2]


# (lanes in a simdgroup, first lane with a value, values in a row)
SHAPES = [(32, 0, 32), (32, 5, 20), (32, 31, 1), (32, 0, 1), (64, 0, 64), (64, 30, 34), (64, 40, 24)]


class Shim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.exe = harness.build_shim(pathlib.Path(cls.dir.name), CASE.read_text(), DRIVER)["emulated"]

    def run_rows(self, rows, first, size, alone=False):
        cols = len(rows[0])
        raw = b"".join(struct.pack(f"<{cols}I", *r) for r in rows)
        r = subprocess.run([str(self.exe), str(len(rows)), str(first), str(cols), str(size), str(int(alone))], input=raw,
                           capture_output=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = [[int(w, 16) for w in line.split()] for line in r.stdout.decode().splitlines()]
        self.assertEqual(len(out), len(rows) + 1)
        return out

    def test_every_vote_equals_the_reference(self):
        for seed, (size, first, cols) in enumerate(SHAPES):
            with self.subTest(size=size, first=first, cols=cols):
                rows = rows_for(cols, seed)
                out = self.run_rows(rows, first, size)
                # the simdgroup past the last row writes nothing
                self.assertEqual(out[-1], [0xDEADBEEF] * 9)
                for i, row in enumerate(rows):
                    self.assertEqual(out[i], reference(row, first, size), f"row {i}")

    def test_the_rows_reach_each_outcome(self):
        # what the comparison above stands on: the rows make every vote return both answers
        seen = [set() for _ in range(9)]
        for seed, (size, first, cols) in enumerate(SHAPES):
            for row in rows_for(cols, seed):
                for word, got in zip(seen, reference(row, first, size)):
                    word.add(got)
        self.assertEqual(seen[1], {0, 1})                       # simd_any
        self.assertEqual(seen[2], {0, 1})                       # simd_all
        self.assertTrue(any(hi for hi in seen[4]))              # a negative vote above lane 31
        self.assertTrue({0, 5, 30, 31, 40} <= seen[7])          # simd_is_first on a lane other than 0
        self.assertEqual({f & 1 for f in seen[8]}, {0, 1})      # simd_vote::all with and without inactive lanes
        self.assertEqual({f >> 2 for f in seen[8]}, {0, 1})     # a ballot that every lane of the simdgroup won
        self.assertIn(QNAN, seen[0])

    def test_votes_of_lone_threads_fail_the_comparison(self):
        # Negative control. Each lane runs by itself, so a vote sees one thread, as it would if the shim read only its own
        # predicate. Every row with more than one value must then differ from the reference.
        for seed, (size, first, cols) in enumerate(SHAPES):
            if cols == 1:
                continue
            with self.subTest(size=size, first=first, cols=cols):
                rows = rows_for(cols, seed)
                out = self.run_rows(rows, first, size, alone=True)
                for i, row in enumerate(rows):
                    self.assertNotEqual(out[i], reference(row, first, size), f"row {i}")


class FrontDoor(unittest.TestCase):
    def test_each_vote_is_its_subgroup_instruction(self):
        clang, opt, clspv = (harness.tool(*t) for t in (("CLANG", "clang"), ("OPT", "opt"), ("CLSPV", "clspv")))
        val, dis = harness.tool("SPIRV_VAL", "spirv-val"), harness.tool("SPIRV_DIS", "spirv-dis")
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, CLANG=clang, OPT=opt, CLSPV=clspv,
                       PATH=os.pathsep.join([str(pathlib.Path(val).parent), os.environ["PATH"]]))
            r = subprocess.run([sys.executable, str(ROOT / "tools/m2v-compile"), "--msl", str(CASE), "--out", td,
                                "--cache", str(pathlib.Path(td) / "cache")], env=env, capture_output=True, text=True, timeout=600)
            spv = pathlib.Path(td) / "simd_vote_rows.spv"
            self.assertTrue(spv.exists(), r.stdout + r.stderr)
            r = subprocess.run([val, "--target-env", "vulkan1.3", str(spv)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            text = subprocess.run([dis, "--no-color", str(spv)], capture_output=True, text=True, check=True).stdout
        self.assertRegex(text, r'OpEntryPoint GLCompute %\S+ "simd_vote_rows"')
        self.assertIn("OpCapability GroupNonUniformVote", text)
        self.assertIn("OpCapability GroupNonUniformBallot", text)
        # one instruction per vote in the source: the ballot of the predicate and the ballot of `true` for the active mask
        for op, count in (("Any", 1), ("All", 1), ("Ballot", 2), ("Elect", 1), ("FAdd", 1)):
            self.assertEqual(text.count(f" = OpGroupNonUniform{op} "), count, op)


if __name__ == "__main__":
    unittest.main()
