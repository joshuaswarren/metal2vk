// signbit, called both ways.
//
// A kernel that writes `signbit(v)` gets OpenCL's builtin here, and one that writes `metal::signbit(v)` gets the shim's
// test of the sign bit. Both have to compile, for float, half and bfloat, and both have to tell the sign of a zero and
// of a NaN. One thread owns one element and writes six bits: for each of the three types, the unqualified call and the
// qualified one.
//
// Written for this corpus from that description, not taken from another project. tools/tests/test_signbit.py compiles
// and validates it and runs it on the CPU against a reference. A hardware runner is not included.
#include <metal_stdlib>
using namespace metal;

kernel void signbits(device const float* x [[buffer(0)]],
                     device const half* h [[buffer(1)]],
                     device const bfloat* b [[buffer(2)]],
                     device uint* out [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
  uint bits = 0u;
  if (signbit(x[i])) bits |= 1u;
  if (metal::signbit(x[i])) bits |= 2u;
  if (signbit(h[i])) bits |= 4u;
  if (metal::signbit(h[i])) bits |= 8u;
  if (signbit(b[i])) bits |= 16u;
  if (metal::signbit(b[i])) bits |= 32u;
  out[i] = bits;
}
