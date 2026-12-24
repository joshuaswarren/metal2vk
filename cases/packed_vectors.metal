// Packed vectors as members and as arrays, at the offsets Metal gives them. tools/tests/test_layouts.py runs the kernel on the CPU on
// bytes laid out by hand and compiles it to SPIR-V.
#include <metal_stdlib>
using namespace metal;

struct PackedArgs {
  half tag;                  // byte 0
  packed_vec<half, 4> bias;  // 2: the alignment of a half, not of a half4
  float scale;               // 12
  packed_float3 origin;      // 16
  packed_half3 step;         // 28: directly after 12 bytes
  ushort count;              // 34: directly after 6 bytes
};                           // 36
static_assert(sizeof(PackedArgs) == 36, "the packed members leave no gaps");

kernel void packed_rows(constant PackedArgs& p [[buffer(0)]],
                        device const packed_bfloat3* x [[buffer(1)]],
                        device packed_float3* out [[buffer(2)]],
                        device packed_half3* steps [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
  if (i >= p.count) return;
  out[i] = float3(x[i]) * p.scale + float3(p.origin);
  half3 s = half3(p.step);
  s[0] += p.bias[i & 3u];
  steps[i] = s;
  steps[i][2] = p.tag;  // one element, and not its neighbour in the next triple
}
