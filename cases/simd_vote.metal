// SIMD-group votes: the guard a quantized kernel puts in front of its fast path.
//
// One simdgroup owns one row of x, one value per thread. The fast path sums the row with simd_sum, and that sum means
// nothing when a value is a NaN or an infinity. So the simdgroup votes first: simd_any tells every thread whether some
// thread holds such a value, and they all take the guard path together. The first active thread then writes the result
// and what every other vote returned for the row.
//
// Threads outside [first, first + cols) return at once. They are inactive for every vote after that, which is the case
// that separates simd_all from simd_ballot(...).all().
//
// Written for this corpus from that description, not taken from another project. tools/tests/test_simd_vote.py compiles
// and validates it and runs it on the CPU against a reference. A hardware runner is not included.
#include <metal_stdlib>
using namespace metal;

struct VoteArgs {
  uint rows;
  uint first;  // the lane that holds a row's first value
  uint cols;   // values in a row
};

struct VoteRow {
  float sum;          // simd_sum of the row, or a quiet NaN when a value is not finite
  uint any_bad;       // simd_any(the value is not finite)
  uint all_positive;  // simd_all(value > 0)
  uint negative_lo;   // simd_ballot(value < 0), bits 0 to 31
  uint negative_hi;   // bits 32 to 63
  uint active_lo;     // simd_active_threads_mask()
  uint active_hi;
  uint first;         // the lane for which simd_is_first() holds
  uint flags;         // bit 0: the active mask's all(); bit 1: the negative ballot's any(); bit 2: its all()
};

kernel void simd_vote_rows(device const float* x [[buffer(0)]],
                           device VoteRow* out [[buffer(1)]],
                           constant VoteArgs& p [[buffer(2)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint sgs [[simdgroups_per_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg * sgs + sg;
  if (row >= p.rows || lane < p.first || lane >= p.first + p.cols) return;
  const float v = x[row * p.cols + (lane - p.first)];
  const bool bad = simd_any((as_type<uint>(v) & 0x7F800000u) == 0x7F800000u);
  const bool all_positive = simd_all(v > 0.0f);
  const simd_vote negative = simd_ballot(v < 0.0f);
  const simd_vote active = simd_active_threads_mask();
  float sum = as_type<float>(0x7FC00000u);
  if (!bad) sum = simd_sum(v);
  if (!simd_is_first()) return;
  const simd_vote::vote_t n = simd_vote::vote_t(negative), a = simd_vote::vote_t(active);
  device VoteRow& o = out[row];
  o.sum = sum;
  o.any_bad = bad ? 1u : 0u;
  o.all_positive = all_positive ? 1u : 0u;
  o.negative_lo = uint(n);
  o.negative_hi = uint(n >> 32);
  o.active_lo = uint(a);
  o.active_hi = uint(a >> 32);
  o.first = lane;
  o.flags = (active.all() ? 1u : 0u) | (negative.any() ? 2u : 0u) | (negative.all() ? 4u : 0u);
}
