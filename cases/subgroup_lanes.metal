// The bitwise reductions, the products and the quad reductions over a simdgroup with lanes that have already returned, the lane moves of
// bfloat and bfloat vectors, and the shifts with a filling. tools/tests/test_subgroup_lanes.py runs the kernels on the CPU against a
// reference and compiles them to SPIR-V.
#include <metal_stdlib>
using namespace metal;

struct LaneArgs {
  uint rows;
  uint first;  // the lane that holds a row's first value: the lanes before it return at once
  uint cols;   // values in a row: the lanes after the last one return at once
};

struct BitRow {
  uint any;      // simd_or of 32-bit words
  uint all;      // simd_and
  uint parity;   // simd_xor
  uint halves;   // simd_or of the low 16 bits, and simd_and of the high 16 bits above it
  int smallest;  // simd_and of a signed 16-bit value, sign-extended
  uint pair;     // simd_xor of a uint2, its two words folded with a rotation
};

kernel void simd_bit_rows(device const uint* x [[buffer(0)]],
                          device BitRow* out [[buffer(1)]],
                          constant LaneArgs& p [[buffer(2)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows || lane < p.first || lane >= p.first + p.cols) return;
  const uint v = x[row * p.cols + (lane - p.first)];
  BitRow r;
  r.any = simd_or(v);
  r.all = simd_and(v);
  r.parity = simd_xor(v);
  r.halves = uint(simd_or(ushort(v))) | (uint(simd_and(ushort(v >> 16))) << 16);
  r.smallest = int(simd_and(short(v)));
  const uint2 pair = simd_xor(uint2(v, ~v ^ lane));
  r.pair = pair.x ^ ((pair.y << 5) | (pair.y >> 27));
  if (lane == p.first) out[row] = r;
}

struct MoveRow {
  uint word[12];
};

static uint two(bfloat lo, bfloat hi) { return uint(as_type<ushort>(lo)) | (uint(as_type<ushort>(hi)) << 16); }

// One row per simdgroup, every lane running, one MoveRow per lane. The values are bit patterns: a NaN has to keep its payload.
kernel void simd_bfloat_moves(device const ushort* x [[buffer(0)]],
                              device MoveRow* out [[buffer(1)]],
                              constant LaneArgs& p [[buffer(2)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows) return;
  const device ushort* in = x + row * p.cols;
  const bfloat b = as_type<bfloat>(in[lane]);
  const bfloat fill = as_type<bfloat>(ushort(0x7FA5));
  MoveRow r;
  r.word[0] = two(simd_shuffle(b, ushort((lane * 7u + 3u) % p.cols)), simd_shuffle_xor(b, ushort(5)));
  r.word[1] = two(simd_broadcast(b, ushort(9)), simd_broadcast_first(b));
  r.word[2] = two(simd_shuffle_up(b, ushort(3)), simd_shuffle_down(b, ushort(2)));
  r.word[3] = two(simd_shuffle_and_fill_up(b, fill, ushort(4)), simd_shuffle_and_fill_down(b, fill, ushort(6)));
  r.word[4] = two(simd_shuffle_rotate_up(b, ushort(1)), simd_shuffle_rotate_down(b, ushort(5)));
  bfloat4 v;
  v[0] = b;
  v[1] = as_type<bfloat>(ushort(in[lane] ^ 0x8000u));
  v[2] = as_type<bfloat>(ushort(lane));
  v[3] = as_type<bfloat>(ushort(0xFFFFu - lane));
  const bfloat4 s = simd_shuffle_xor(v, ushort(1));
  r.word[5] = two(s[0], s[1]);
  r.word[6] = two(s[2], s[3]);
  const bfloat4 f = simd_broadcast_first(v);
  r.word[7] = two(f[0], f[2]);
  const float n = float(lane);
  const bfloat4 sum = simd_sum(bfloat4(bfloat(n), bfloat(-n), bfloat(1.0f), bfloat(float(lane & 3u))));
  r.word[8] = two(sum[0], sum[1]);
  r.word[9] = two(sum[2], sum[3]);
  const uint factor = 2u * lane + 3u;  // odd, so no product of them is 0 modulo 2^32
  r.word[10] = __metal_simd_prefix_inclusive_product(factor);
  r.word[11] = __metal_simd_prefix_exclusive_product(factor);
  out[row * p.cols + lane] = r;
}

struct FoldRow {
  uint word[16];
};

// One FoldRow per lane that runs. A lane whose value is all ones returns first, so any set of lanes can be missing, also inside a quad.
kernel void simd_fold_rows(device const uint* x [[buffer(0)]],
                           device FoldRow* out [[buffer(1)]],
                           constant LaneArgs& p [[buffer(2)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows || lane < p.first || lane >= p.first + p.cols) return;
  const uint at = row * p.cols + (lane - p.first);
  const uint v = x[at];
  if (v == 0xFFFFFFFFu) return;
  FoldRow r;
  const uint factor = v | 1u;  // odd, so no product of them is 0 modulo 2^32
  r.word[0] = simd_product(factor);
  r.word[1] = simd_prefix_inclusive_product(factor);
  r.word[2] = simd_prefix_exclusive_product(factor);
  r.word[3] = quad_sum(v);
  r.word[4] = quad_max(v);
  r.word[5] = quad_min(v);
  const float small = float(v & 15u) - 4.0f;  // every sum of four of them is exact in bfloat
  r.word[6] = as_type<uint>(quad_sum(small));
  const bfloat4 q = quad_sum(bfloat4(bfloat(small), bfloat(-small), bfloat(1.0f), bfloat(float(lane & 3u))));
  r.word[7] = two(q[0], q[1]);
  r.word[8] = two(q[2], q[3]);
  r.word[9] = as_type<uint>(__metal_simd_xor(as_type<float>(v)));
  const uint2 wide = as_type<uint2>(__metal_simd_xor(as_type<ulong>(uint2(v, v * 0x9E3779B9u))));
  r.word[10] = wide.x ^ (wide.y << 7 | wide.y >> 25);
  r.word[11] = uint(__metal_simd_xor(ushort(v))) | uint(as_type<ushort>(quad_max(bfloat(small)))) << 16;
  // powers of two and signs: exact in bfloat, and at most 2^64
  const bfloat4 f(bfloat(v & 16u ? 2.0f : 1.0f), bfloat(v & 32u ? -1.0f : 1.0f), bfloat(1.0f), bfloat(v & 64u ? 0.5f : 1.0f));
  const bfloat4 whole = simd_product(f), upto = simd_prefix_inclusive_product(f);
  r.word[12] = two(whole[0], whole[1]);
  r.word[13] = two(whole[2], whole[3]);
  r.word[14] = two(upto[0], upto[1]);
  r.word[15] = two(upto[2], upto[3]);
  out[at] = r;
}

struct FillRow {
  uint word[8];
};

// One FillRow per lane that runs. The value and the filling differ from lane to lane, so a word names the lane and the operand it came
// from. With the last lanes missing the shifts up are defined, and with the first ones missing the shifts down: only there does every
// value come from a lane that runs.
kernel void simd_fill_rows(device const uint* x [[buffer(0)]],
                           device FillRow* out [[buffer(1)]],
                           constant LaneArgs& p [[buffer(2)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint size [[threads_per_simdgroup]]) {
  if (row >= p.rows || lane < p.first || lane >= p.first + p.cols) return;
  const uint at = row * p.cols + (lane - p.first);
  const uint v = x[at], f = ~v;
  const bfloat4 a = bfloat4(bfloat(float(lane))), b = bfloat4(bfloat(float(lane + 64u)));  // exact in bfloat
  if (p.first == 0u) {
    out[at].word[0] = simd_shuffle_and_fill_up(v, f, ushort(4));
    out[at].word[1] = simd_shuffle_and_fill_up(v, f, ushort(3), ushort(8));
    out[at].word[2] = simd_shuffle_and_fill_up(v, f, ushort(size));
    const bfloat4 up = simd_shuffle_and_fill_up(a, b, ushort(4));
    out[at].word[3] = uint(float(up[0])) | (uint(float(up[3])) << 16);
  }
  if (p.first + p.cols == size) {
    out[at].word[4] = simd_shuffle_and_fill_down(v, f, ushort(6));
    out[at].word[5] = simd_shuffle_and_fill_down(v, f, ushort(3), ushort(8));
    out[at].word[6] = simd_shuffle_and_fill_down(v, f, ushort(size));
    const bfloat4 down = simd_shuffle_and_fill_down(a, b, ushort(6));
    out[at].word[7] = uint(float(down[0])) | (uint(float(down[3])) << 16);
  }
}
