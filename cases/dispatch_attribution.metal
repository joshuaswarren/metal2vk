#include <metal_stdlib>
using namespace metal;

// Dispatch-cost attribution kernels for m2v-test.py (cases empty_submit, warm_dispatch, waw_repeat, raw_chain).
// Both apply one LCG step, x * 1664525 + 1013904223 (mod 2^32), so every result is exact.
//   waw_affine: out = step(in). N dispatches in one submit all write the same `out` from the same `in`: a repeated
//               write-after-write; the final value is one step of `in` whatever N is.
//   raw_lcg:    x = step(x) in place. Each dispatch reads the previous dispatch's result (read-after-write), so N
//               dispatches leave step^N(x0); a dropped, repeated or unordered dispatch gives a different value.
// Each dispatch reads 4 * count bytes and writes 4 * count bytes. Synthetic input only.
kernel void waw_affine(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]],
                       const uint count, uint i [[thread_position_in_grid]]) {
  if (i < count) out[i] = in[i] * 1664525u + 1013904223u;
}

kernel void raw_lcg(device uint* x [[buffer(0)]], const uint count, uint i [[thread_position_in_grid]]) {
  if (i < count) x[i] = x[i] * 1664525u + 1013904223u;
}
