#!/usr/bin/env python3
"""simd_or, simd_and and simd_xor, the lane moves of bfloat (shuffles, broadcasts, fills, rotations, on scalars and vectors), the
products and the quad reductions, and which lane a shift with a filling reads.

cases/subgroup_lanes.metal has a kernel for each group, checked two ways:

  Shim       the kernels compiled for this machine and run with one thread per lane. A subgroup operation is a meeting of the
             lanes that are still running, so a lane that returned early is inactive, as on a GPU: its value must not reach a
             reduction, and a shuffle that reads it, or that only some lanes reach, is an error, because SPIR-V leaves a shuffle
             from an inactive lane undefined. The words are compared with a reference written in Python on the bit patterns.
  FrontEnd   the LLVM IR for the SPIR target. A bfloat has to change lanes as an integer: through float, a device may change a
             NaN. This machine cannot show that, because x86 itself moves a bfloat by way of float. Needs CLANG and OPT.
  FrontDoor  tools/m2v-compile on the .metal source gives spirv-val clean modules. Needs CLANG, OPT and CLSPV.

None of this is a GPU run. A missing tool skips its layer, or fails it when M2V_REQUIRE_E2E is set.
"""
import functools
import math
import operator
import os
import pathlib
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CASE = ROOT / "cases" / "subgroup_lanes.metal"
sys.path.insert(0, str(HERE))
import test_coopmat_epilogue as harness
from test_layouts import BF16_NARROWING, require_spir_bfloat

# clang predeclares these for SPIR targets only, and the shim's templates look them up where they are defined. Without nomerge the x86
# backend joins the calls at the end of two branches into one, and a shuffle that only some lanes reach would go unseen.
DECLS = "".join(f"__attribute__((nomerge)) {f};\n" for f in (
    "uint sub_group_shuffle(uint, uint)", "float sub_group_shuffle(float, uint)", "uint sub_group_shuffle_xor(uint, uint)",
    "float sub_group_shuffle_xor(float, uint)", "uint sub_group_broadcast(uint, uint)", "uint sub_group_broadcast_first(uint)"))

DRIVER = BF16_NARROWING + r"""
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
typedef unsigned uint;
struct LaneArgs { uint rows, first, cols; };
struct BitRow { uint word[6]; };
struct MoveRow { uint word[12]; };
struct FoldRow { uint word[16]; };
struct FillRow { uint word[8]; };
extern "C" void simd_bit_rows(const uint* x, BitRow* out, const LaneArgs* p, uint row, uint lane);
extern "C" void simd_bfloat_moves(const unsigned short* x, MoveRow* out, const LaneArgs* p, uint row, uint lane);
extern "C" void simd_fold_rows(const uint* x, FoldRow* out, const LaneArgs* p, uint row, uint lane);
extern "C" void simd_fill_rows(const uint* x, FillRow* out, const LaneArgs* p, uint row, uint lane, uint size);

// A simdgroup is one thread per lane. An operation is a meeting: a lane leaves its operand and waits until every lane that
// is still running has left one too. A lane that has returned is inactive, and nobody waits for it.
static uint size;
static thread_local uint lane;
static std::mutex m;
static std::condition_variable cv;
static uint running, waiting, meetings;
struct Seats { bool here[64]; const void* call[64]; uint value[64]; };
#define CALL __builtin_return_address(0)  // the place in the kernel an operation is called from
static Seats seats, result;

static void conclude() {  // with m held, once every running lane has a seat
  int first = -1;
  for (uint l = 0; l < size; l++) {
    if (!seats.here[l]) continue;
    if (first < 0) first = l;
    // Two calls are two instructions, and the lanes of one are inactive in the other, also when both are shuffles.
    if (seats.call[l] != seats.call[first]) { std::fputs("the lanes of a simdgroup are at different operations\n", stderr); std::_Exit(3); }
  }
  result = seats;
  std::memset(seats.here, 0, sizeof seats.here);
  waiting = 0;
  meetings++;
  cv.notify_all();
}

static Seats meet(const void* call, uint value) {
  std::unique_lock<std::mutex> lock(m);
  seats.here[lane] = true;
  seats.value[lane] = value;
  seats.call[lane] = call;
  const uint mine = meetings;
  if (++waiting == running) conclude();
  else cv.wait(lock, [&] { return meetings != mine; });
  return result;
}

static uint from(const Seats& s, uint l) {
  if (l >= size || !s.here[l]) { std::fputs("a value was read from a lane that is not running\n", stderr); std::_Exit(3); }
  return s.value[l];
}
uint get_sub_group_size() { return size; }
uint get_sub_group_local_id() { return lane; }
uint sub_group_shuffle(uint v, uint l) { return from(meet(CALL, v), l); }
uint sub_group_shuffle_xor(uint v, uint mask) { return from(meet(CALL, v), lane ^ mask); }
static uint bits_of(float v) { uint b; std::memcpy(&b, &v, 4); return b; }
static float float_of(uint b) { float v; std::memcpy(&v, &b, 4); return v; }
float sub_group_shuffle(float v, uint l) { return float_of(from(meet(CALL, bits_of(v)), l)); }
float sub_group_shuffle_xor(float v, uint mask) { return float_of(from(meet(CALL, bits_of(v)), lane ^ mask)); }
typedef uint uint4 __attribute__((vector_size(16)));
uint4 sub_group_ballot(int pred) {
  const Seats s = meet(CALL, pred != 0);
  uint4 b = {0, 0, 0, 0};
  for (uint l = 0; l < size; l++) if (s.here[l] && s.value[l]) b[l / 32] |= 1u << l % 32;
  return b;
}
uint popcount(uint v) { return __builtin_popcount(v); }
uint sub_group_broadcast(uint v, uint l) { return from(meet(CALL, v), l); }
uint sub_group_broadcast_first(uint v) {
  const Seats s = meet(CALL, v);
  uint l = 0;
  while (!s.here[l]) l++;
  return s.value[l];
}
uint sub_group_reduce_add(uint v) {
  const Seats s = meet(CALL, v);
  uint sum = 0;
  for (uint l = 0; l < size; l++) if (s.here[l]) sum += s.value[l];
  return sum;
}
float sub_group_reduce_add(float v) {
  uint bits;
  std::memcpy(&bits, &v, 4);
  const Seats s = meet(CALL, bits);
  float sum = 0, x;
  for (uint l = 0; l < size; l++) if (s.here[l]) { std::memcpy(&x, &s.value[l], 4); sum += x; }
  return sum;
}

int main(int, char** argv) {
  enum { BITS, MOVES, FOLDS, FILLS };
  const int kernel = atoi(argv[1]);
  const LaneArgs p = {(uint)atoi(argv[2]), (uint)atoi(argv[3]), (uint)atoi(argv[4])};
  size = atoi(argv[5]);
  std::vector<uint> x(p.rows * p.cols);
  if (fread(x.data(), 4, x.size(), stdin) != x.size()) return 2;
  std::vector<unsigned short> half(x.begin(), x.end());
  std::vector<uint> out(kernel == BITS ? p.rows * 6 : p.rows * p.cols * (kernel == MOVES ? 12 : kernel == FILLS ? 8 : 16), 0xDEADBEEFu);
  for (uint row = 0; row <= p.rows; row++) {  // one simdgroup past the last row
    running = size;
    std::vector<std::thread> lanes;
    for (uint l = 0; l < size; l++) lanes.emplace_back([&, row, l] {
      lane = l;
      if (kernel == MOVES) simd_bfloat_moves(half.data(), (MoveRow*)out.data(), &p, row, l);
      else if (kernel == FOLDS) simd_fold_rows(x.data(), (FoldRow*)out.data(), &p, row, l);
      else if (kernel == FILLS) simd_fill_rows(x.data(), (FillRow*)out.data(), &p, row, l, size);
      else simd_bit_rows(x.data(), (BitRow*)out.data(), &p, row, l);
      std::lock_guard<std::mutex> lock(m);
      if (--running && waiting == running) conclude();
    });
    for (std::thread& t : lanes) t.join();
  }
  for (uint w : out) printf("%08x\n", w);
}
"""

M32 = 0xFFFFFFFF


def bit_rows(cols, seed):
    """Rows that tell a count from a bit: one bit in every lane (the largest count), in one lane, in none, in all but one."""
    rng = random.Random(seed)
    lone = rng.randrange(cols)
    return [
        [rng.getrandbits(32) for _ in range(cols)],
        [M32] * cols,
        [0] * cols,
        [1 << rng.randrange(32) if i == lone else 0 for i in range(cols)],
        [M32 ^ (1 << rng.randrange(32)) if i == lone else M32 for i in range(cols)],
        [0x80808080] * cols,
        [rng.getrandbits(32) | 0x80010000 for _ in range(cols)],
        [rng.getrandbits(32) & rng.getrandbits(32) & rng.getrandbits(32) for _ in range(cols)],
    ]


def bit_reference(row, first):
    def fold(op, vals):
        return functools.reduce(op, vals)
    every, any_, odd = operator.and_, operator.or_, operator.xor
    low = fold(every, [v & 0xFFFF for v in row])
    x, y = fold(odd, row), fold(odd, [~v & M32 ^ (first + i) for i, v in enumerate(row)])
    return [fold(any_, row), fold(every, row), x,
            fold(any_, [v & 0xFFFF for v in row]) | fold(every, [v >> 16 for v in row]) << 16,
            low | (0xFFFF0000 if low & 0x8000 else 0),
            x ^ ((y << 5 | y >> 27) & M32)]


def move_reference(row, lane):
    n, fill = len(row), 0x7FA5

    def bf(v):  # the 16 bits of a small whole number: exact in bfloat
        b = struct.unpack("<I", struct.pack("<f", float(v)))[0]
        assert b & 0xFFFF == 0
        return b >> 16

    def two(lo, hi):
        return lo | hi << 16
    first, other = row[0], row[lane ^ 1]
    return [two(row[(lane * 7 + 3) % n], row[lane ^ 5]),
            two(row[9], first),
            two(row[lane - 3] if lane >= 3 else row[lane], row[lane + 2] if lane + 2 < n else row[lane]),
            two(row[lane - 4] if lane >= 4 else fill, row[lane + 6] if lane + 6 < n else fill),
            two(row[(lane - 1) % n], row[(lane + 5) % n]),
            two(other, other ^ 0x8000), two(lane ^ 1, 0xFFFF - (lane ^ 1)),
            two(first, 0),
            two(bf(sum(range(n))), bf(-sum(range(n)))), two(bf(n), bf(sum(i & 3 for i in range(n)))),
            math.prod(2 * i + 3 for i in range(lane + 1)) & M32, math.prod(2 * i + 3 for i in range(lane)) & M32]


GONE = M32  # a lane with this value returns before the first operation


def fold_rows(cols, seed):
    """Every lane runs; one is missing; one is left; half of them; and one lane gone from each quad."""
    rng = random.Random(seed)
    lone = rng.randrange(cols)

    def row(runs):
        return [rng.randrange(M32) if runs(i) else GONE for i in range(cols)]
    return [row(lambda i: True), row(lambda i: i != lone), row(lambda i: i == lone), row(lambda i: rng.random() < 0.5),
            row(lambda i: i % 4 != 3), row(lambda i: i % 4 != 1), row(lambda i: i % 4 == 2), row(lambda i: i % 8 < 4)]


def fold_reference(row, first):
    """The words simd_fold_rows writes for each value of a row, None for a lane that returned."""
    def bf(v):
        b = struct.unpack("<I", struct.pack("<f", float(v)))[0]
        assert b & 0xFFFF == 0, "the value is not exact in bfloat"
        return b >> 16

    def product(vals):
        return functools.reduce(lambda a, b: a * b & M32, vals, 1)
    run = {first + i: v for i, v in enumerate(row) if v != GONE}

    def factors(lanes):  # the products of the bfloat4 over some lanes, as two words
        f = [math.prod((2.0 if v & 16 else 1.0, -1.0 if v & 32 else 1.0, 1.0, 0.5 if v & 64 else 1.0)[e] for v in lanes) for e in range(4)]
        return [bf(f[0]) | bf(f[1]) << 16, bf(f[2]) | bf(f[3]) << 16]
    odd = functools.reduce(operator.xor, run.values(), 0)
    high = functools.reduce(operator.xor, (v * 0x9E3779B9 & M32 for v in run.values()), 0)
    out = []
    for lane in range(first, first + len(row)):
        if lane not in run:
            out.append(None)
            continue
        quad = {k: run[k] for k in range(lane & ~3, (lane & ~3) + 4) if k in run}
        small = [float((v & 15) - 4) for v in quad.values()]
        total, minus = (functools.reduce(operator.add, vals) for vals in (small, [-v for v in small]))  # floats: zeros keep their sign
        out.append([product(v | 1 for v in run.values()), product(v | 1 for k, v in run.items() if k <= lane),
                    product(v | 1 for k, v in run.items() if k < lane),
                    sum(quad.values()) & M32, max(quad.values()), min(quad.values()),
                    bf(total) << 16, bf(total) | bf(minus) << 16, bf(len(quad)) | bf(sum(k & 3 for k in quad)) << 16,
                    odd, odd ^ (high << 7 & M32 | high >> 25), odd & 0xFFFF | bf(max(small)) << 16,
                    *factors(run.values()), *factors([v for k, v in run.items() if k <= lane])])
    return out


def fill_reference(row, first, size):
    """The words simd_fill_rows writes for each lane that runs, by the Metal specification: a shift past the edge of a block goes on in
    the filling from the other edge. When that lane does not run, the filling is the reader's own."""
    lanes = range(first, first + len(row))
    value = {first + i: v for i, v in enumerate(row)}
    fill = {lane: v ^ M32 for lane, v in value.items()}
    small, large = {lane: lane for lane in lanes}, {lane: lane + 64 for lane in lanes}

    def shifted(data, filling, lane, by, block):  # by is negative for a shift up
        start, at = lane - lane % block, lane % block + by
        return data[start + at] if 0 <= at < block else filling.get(start + at % block, filling[lane])

    def words(lane, by, runs):
        if not runs:
            return [0xDEADBEEF] * 4
        wide = shifted(small, large, lane, by, size)
        sign = by // abs(by)
        return [shifted(value, fill, lane, by, size), shifted(value, fill, lane, 3 * sign, 8), shifted(value, fill, lane, size * sign, size),
                wide | wide << 16]
    return [words(lane, -4, first == 0) + words(lane, 6, first + len(row) == size) for lane in lanes]


# (lanes in a simdgroup, first lane with a value, values in a row)
SHAPES = [(32, 0, 32), (32, 5, 20), (32, 31, 1), (64, 0, 64), (64, 30, 33)]
# with lanes missing at the end, and at the start: the lane at the other edge of a block runs for some lanes and not for others
FILL_SHAPES = [(32, 0, 32), (64, 0, 64), (32, 0, 30), (32, 2, 30), (64, 0, 33), (64, 31, 33)]
BITS, MOVES, FOLDS, FILLS = range(4)  # the driver's numbers for the kernels


class Shim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        with mock.patch.object(harness, "SHIM_HEAD", DECLS + harness.SHIM_HEAD):
            cls.exe = harness.build_shim(pathlib.Path(cls.dir.name), CASE.read_text(), DRIVER)["emulated"]

    def run_rows(self, kernel, rows, first, size):
        cols = len(rows[0])
        raw = b"".join(struct.pack(f"<{cols}I", *r) for r in rows)
        r = subprocess.run([str(self.exe), str(kernel), str(len(rows)), str(first), str(cols), str(size)], input=raw,
                           capture_output=True, timeout=300, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        words, width = [int(w, 16) for w in r.stdout.split()], {BITS: 6, MOVES: 12, FOLDS: 16, FILLS: 8}[kernel]
        return [words[i:i + width] for i in range(0, len(words), width)]

    def test_bitwise_reductions_skip_inactive_lanes(self):
        for seed, (size, first, cols) in enumerate(SHAPES):
            rows = bit_rows(cols, seed)
            out = self.run_rows(BITS, rows, first, size)
            for i, row in enumerate(rows):
                with self.subTest(size=size, first=first, cols=cols, row=i):
                    self.assertEqual([f"{w:08x}" for w in out[i]], [f"{w:08x}" for w in bit_reference(row, first)])

    def test_products_and_quads_skip_inactive_lanes(self):
        for seed, (size, first, cols) in enumerate(SHAPES):
            rows = fold_rows(cols, seed)
            out = self.run_rows(FOLDS, rows, first, size)
            for i, row in enumerate(rows):
                for k, want in enumerate(fold_reference(row, first)):
                    with self.subTest(size=size, first=first, cols=cols, row=i, lane=first + k):
                        self.assertEqual([f"{w:08x}" for w in out[i * cols + k]], [f"{w:08x}" for w in want or [0xDEADBEEF] * 16])

    def test_a_fill_goes_on_from_the_other_edge_of_the_block(self):
        rng = random.Random(11)
        for size, first, cols in FILL_SHAPES:
            rows = [[rng.getrandbits(32) for _ in range(cols)] for _ in range(2)]
            out = self.run_rows(FILLS, rows, first, size)
            for i, row in enumerate(rows):
                for k, want in enumerate(fill_reference(row, first, size)):
                    with self.subTest(size=size, first=first, cols=cols, row=i, lane=first + k):
                        self.assertEqual([f"{w:08x}" for w in out[i * cols + k]], [f"{w:08x}" for w in want])

    def test_the_fill_reference_is_the_table_of_the_specification(self):
        # one simdgroup of 8 lanes, values 0..7 and their complements: up by 4 and down by 6
        got = fill_reference(list(range(8)), 0, 8)
        self.assertEqual([w[0] for w in got], [M32 ^ 4, M32 ^ 5, M32 ^ 6, M32 ^ 7, 0, 1, 2, 3])
        self.assertEqual([w[4] for w in got], [6, 7, M32 ^ 0, M32 ^ 1, M32 ^ 2, M32 ^ 3, M32 ^ 4, M32 ^ 5])

    def test_bfloat_moves_keep_every_bit(self):
        rng = random.Random(7)
        for size in (32, 64):
            rows = [[rng.getrandbits(16) for _ in range(size)],
                    [0x7F81 + i for i in range(size)],   # signalling NaNs, one payload per lane
                    [0xFF80 | i for i in range(size)]]   # -inf and negative NaNs
            out = self.run_rows(MOVES, rows, 0, size)
            for i, row in enumerate(rows):
                for lane in range(size):
                    with self.subTest(size=size, row=i, lane=lane):
                        self.assertEqual([f"{w:08x}" for w in out[i * size + lane]],
                                         [f"{w:08x}" for w in move_reference(row, lane)])


# the sweep's own entry point, in a process of its own: it reads the tools from the environment when it is imported
LLVM_IR = r"""
import pathlib, sys
sys.path.insert(0, sys.argv[1])
import m2v_sweep
row, paths = m2v_sweep.compile_entry(pathlib.Path(sys.argv[2]), sys.argv[4], outdir=pathlib.Path(sys.argv[3]), setname="cases", use_spv=False)
if row["ir"] != "ok":
    sys.exit(row["error"])
print(pathlib.Path(paths["ll"]).read_text())
"""


class FrontEnd(unittest.TestCase):
    def test_a_bfloat_changes_lanes_as_an_integer(self):
        env = dict(os.environ, CLANG=harness.tool("CLANG", "clang"), OPT=harness.tool("OPT", "opt"))
        require_spir_bfloat()
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run([sys.executable, "-c", LLVM_IR, str(ROOT / "sweep"), str(CASE), td, "simd_bfloat_moves"],
                               env=env, capture_output=True, text=True, timeout=600, check=False)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        calls = re.findall(r"call [^\n]*@(_Z\d+sub_group_(?:shuffle|shuffle_xor|broadcast|broadcast_first)[a-zA-Z0-9_]*)\(", r.stdout)
        self.assertEqual(set(calls), {"_Z17sub_group_shufflejj", "_Z21sub_group_shuffle_xorjj", "_Z19sub_group_broadcastjj",
                                      "_Z25sub_group_broadcast_firstj"})


class FrontDoor(unittest.TestCase):
    def test_the_kernels_are_valid_spirv(self):
        clang, opt, clspv = (harness.tool(*t) for t in (("CLANG", "clang"), ("OPT", "opt"), ("CLSPV", "clspv")))
        val, dis = harness.tool("SPIRV_VAL", "spirv-val"), harness.tool("SPIRV_DIS", "spirv-dis")
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, CLANG=clang, OPT=opt, CLSPV=clspv,
                       PATH=os.pathsep.join([str(pathlib.Path(val).parent), os.environ["PATH"]]))
            text = {}
            for name in ("simd_bit_rows", "simd_bfloat_moves", "simd_fold_rows", "simd_fill_rows"):
                r = subprocess.run([sys.executable, str(ROOT / "tools/m2v-compile"), "--msl", str(CASE), "--name", name, "--out", td,
                                    "--cache", str(pathlib.Path(td) / "cache")], env=env, capture_output=True, text=True, timeout=600,
                                   check=False)
                spv = pathlib.Path(td) / f"{name}.spv"
                self.assertTrue(spv.exists(), r.stdout + r.stderr)
                v = subprocess.run([val, "--target-env", "vulkan1.3", str(spv)], capture_output=True, text=True, check=False)
                self.assertEqual(v.returncode, 0, v.stdout + v.stderr)
                text[name] = subprocess.run([dis, "--no-color", str(spv)], capture_output=True, text=True, check=True).stdout
        # the reductions are additions over the lanes that run, and no lane reads another one's value
        self.assertIn("OpGroupNonUniformIAdd", text["simd_bit_rows"])
        self.assertNotIn("OpGroupNonUniformShuffle", text["simd_bit_rows"])
        self.assertIn("OpGroupNonUniformShuffle", text["simd_bfloat_moves"])
        self.assertIn("OpGroupNonUniformBroadcastFirst", text["simd_bfloat_moves"])
        # the lanes that run are asked for before any of them is read
        for name in ("simd_fold_rows", "simd_fill_rows"):
            self.assertRegex(text[name], r"(?s)OpGroupNonUniformBallot .*OpGroupNonUniformShuffle")


if __name__ == "__main__":
    unittest.main()
