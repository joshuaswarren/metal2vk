#include <metal_stdlib>
using namespace metal;

// fma() on boundary operands, one triple (a, b, c) per lane: out[i] = fma(in[3i], in[3i+1], in[3i+2]).
// The two entries are the same code. m2v-test.py fma_domain / fma_general expects fma_software compiled with the
// default recipe (--native-builtins none: clspv's software fallback) and fma_native with --native-builtins fma (the
// device instruction), and compares both bit for bit with an exact CPU oracle. Synthetic boundary values only.
kernel void fma_software(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                         const uint count, uint i [[thread_position_in_grid]]) {
  if (i < count) out[i] = fma(in[3u * i], in[3u * i + 1u], in[3u * i + 2u]);
}

kernel void fma_native(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                       const uint count, uint i [[thread_position_in_grid]]) {
  if (i < count) out[i] = fma(in[3u * i], in[3u * i + 1u], in[3u * i + 2u]);
}
