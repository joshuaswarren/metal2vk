// bfloat as TensorFold's Qwen4 and Inkling kernels write it.
//
// One thread owns one row of bfloat activations and multiplies it by a row of bfloat weights, eight elements at a
// time. The kernel reads both the way those kernels do:
//
//   - the weights as their bits, four at a time, through `packed_ushort4`. The pointer is at any element, which a
//     packed vector allows;
//   - the activations as two `bfloat4`s that a conditional picks: the row's, or zeros when the row is past the last.
//     The zeros are written three ways: a thread-space constant, `bfloat4(bfloat(0.0f))`, and `bfloat4(0.0bf)`;
//   - both halves joined into `frag<bfloat>`, an alias template of `vec<T, 8>`, by its two-vector constructor, as a
//     functional cast and as a declaration.
//
// It also writes two bfloat literals and the two results of `frexp`, whose exponent Metal takes by reference.
//
// Written for this corpus from that description, not taken from another project. tools/tests/test_bfloat_forms.py
// compiles and validates it and runs it on the CPU against a reference. A hardware runner is not included.
#include <metal_stdlib>
using namespace metal;

namespace bff {
template <typename T>
using frag = vec<T, 8>;
}  // namespace bff

struct BfArgs {
  uint rows;  // rows of x that hold data; a row past them counts as zeros
  uint cols;  // elements a row, a multiple of 8
};

// Four bfloats from any element of w, widened.
inline float4 bf_load4(device const bfloat* p) {
  const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(p));
  return float4(float(as_type<bfloat>(u.x)), float(as_type<bfloat>(u.y)), float(as_type<bfloat>(u.z)), float(as_type<bfloat>(u.w)));
}

// Elements k .. k + 7 of a row. The two conditionals name their zeros differently on purpose.
inline void bf_get(thread bff::frag<bfloat>& f, device const bfloat* x, uint row, uint k, constant BfArgs& a) {
  const bfloat4 zero = bfloat4(0.0bf);
  const bool live = row < a.rows;
  const bfloat4 lo = live ? *(const device bfloat4*)(x + row * a.cols + k) : zero;
  const bfloat4 hi = live ? *reinterpret_cast<const device bfloat4*>(x + row * a.cols + k + 4u) : bfloat4(bfloat(0.0f));
  f = bff::frag<bfloat>(lo, hi);
}

kernel void bfloat_forms(device const bfloat* x [[buffer(0)]],  // rows x cols
                         device const bfloat* w [[buffer(1)]],  // cols + 3
                         device float* out [[buffer(2)]],       // 8 a row
                         constant BfArgs& a [[buffer(3)]],
                         uint row [[thread_position_in_grid]]) {
  const uint shift = row & 3u;  // where this row starts in w: every element offset of a packed read
  float dot = 0.0f;
  float last = 0.0f;
  for (uint k = 0u; k < a.cols; k += 8u) {
    bff::frag<bfloat> f;
    bf_get(f, x, row, k, a);
    const bff::frag<float> wide(bf_load4(w + shift + k), bf_load4(w + shift + k + 4u));
    for (uint e = 0u; e < 8u; ++e) {
      dot += float(f[e]) * wide[e];
    }
    last = float(f[7]);
  }
  int exponent = 0;
  const float mantissa = frexp(dot, exponent);
  float whole = 0.0f;
  const float part = modf(dot * 0.25f, whole);
  device float* o = out + row * 8u;
  o[0] = dot;
  o[1] = mantissa;
  o[2] = float(exponent);
  o[3] = last;
  o[4] = whole;
  o[5] = part;
  // 1.0039063 is nearer to the bfloat 1.0078125 than to 1.0, and the float nearest to it is exactly between the two
  o[6] = float(1.0039063bf) * 128.0f;
  o[7] = float(1.5bf) + float(.25bf) + float(2e2bf);
}
