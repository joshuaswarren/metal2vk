// Two shapes clspv cannot finish as clang writes them, each rewritten by a pass of its own before clspv reads the module.
// sweep/tests/test_clspv_shapes.py reads both passes on text and compiles these kernels to SPIR-V.
#include <metal_stdlib>
using namespace metal;

struct PlanArgs {
  uint tokens;
  uint top_k;
};

// InstCombine folds the check to llvm.umul.with.overflow.i32, which clspv has no lowering for (sweep/mul_overflow_check.py).
kernel void overflow_check(device uint* out [[buffer(0)]], constant PlanArgs& a [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
  if (ulong(a.tokens) * a.top_k > 0xFFFFFFFFul) {
    out[tid] = 0xFFFFFFFFu;
    return;
  }
  out[tid] = a.tokens * a.top_k + tid;
}

// A threadgroup array of bfloat4 that is also addressed by element (sweep/threadgroup_vectors_to_scalars.py).
kernel void threadgroup_bfloat4(device const bfloat* x [[buffer(0)]],
                                device float* out [[buffer(1)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint lane [[thread_position_in_threadgroup]]) {
  threadgroup bfloat4 tg[64];
  threadgroup bfloat* flat = (threadgroup bfloat*)(tg + 8u * (lane & 3u)) + lane;
  flat[0] = x[lane];
  flat[64] = bfloat(float(x[lane]) * 2.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float4 v = float4(tg[lane]) + float4(*(threadgroup const bfloat4*)((threadgroup bfloat*)tg + lane * 4u));
  out[group * 32u + lane] = v.x + v.y + v.z + v.w;
}
