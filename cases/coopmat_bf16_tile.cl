// Case 9 (matmul2d into a cooperative tensor): compiled with M2V_DEFS=-DM2V_MPP_COOPMAT, each 16x16 tile is multiplied as a
// cooperative matrix and handed to the lanes, which ask for their elements by index (docs/coopmat-shapes.md).
//   gemm_bf16_x4   the structure of TensorFold's qwen4/bf16_nax.metal: bfloat operands, K, rows and columns known only at run
//                  time, a 64x64 tile over four simdgroups, B stored [N, K], a per-element epilogue that narrows to bfloat
//   gemm_bf16_tg   threadgroup bfloat operands, accumulate, K = 32
//   gemm_f32_rt    f32 operands, one simdgroup, run-time K
//   gemm_bf16_slices  the K loop of the Qwen4 dense kernels: 64-column slices with static extents, slice<64, 16>(k0, 0),
//                  accumulated in one cooperative tensor
#include "metal_stdlib"
#include "MetalPerformancePrimitives/MetalPerformancePrimitives.h"
using namespace metal;
using namespace mpp::tensor_ops;

typedef dextents<int, 2> E2;

__kernel __attribute__((reqd_work_group_size(128, 1, 1))) void gemm_bf16_x4(
    __global bfloat* x, __global bfloat* w, __global bfloat* y, uint rows, uint n, uint k) {
  const uint m0 = (uint)get_group_id(1) * 64, n0 = (uint)get_group_id(0) * 64;
  tensor<device bfloat, E2, tensor_inline> tx(x, E2(k, rows)), tw(w, E2(k, n));
  constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto sx = tx.slice(0, m0);
  auto sw = tw.slice(0, n0);
  auto acc = op.get_destination_cooperative_tensor<decltype(sx), decltype(sw), float>();
  op.run(sx, sw, acc);
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    const auto idx = acc.get_multidimensional_index(i);
    const uint r = m0 + (uint)idx[1], c = n0 + (uint)idx[0];
    if (r < rows && c < n) y[r * n + c] = bfloat(acc[i] / (1.0f + metal::exp(-acc[i])));
  }
}

__kernel __attribute__((reqd_work_group_size(32, 1, 1))) void gemm_bf16_tg(
    __global bfloat* x, __global bfloat* w, __global float* y) {
  __local bfloat tx[512], tw[512];
  const uint lane = (uint)get_local_id(0);
  for (uint i = lane; i < 512; i += 32) {
    tx[i] = x[i];
    tw[i] = w[i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  tensor<threadgroup bfloat, E2, tensor_inline> ta(tx, E2(32, 16)), tb(tw, E2(16, 32));
  constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto acc = op.get_destination_cooperative_tensor<decltype(ta), decltype(tb), float>();
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    const auto idx = acc.get_multidimensional_index(i);
    acc[i] = y[idx[1] * 16 + idx[0]];
  }
  op.run(ta, tb, acc);
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    const auto idx = acc.get_multidimensional_index(i);
    y[idx[1] * 16 + idx[0]] = acc[i];
  }
}

__kernel __attribute__((reqd_work_group_size(32, 1, 1))) void gemm_f32_rt(
    __global float* x, __global float* w, __global float* y, uint k) {
  tensor<device float, E2, tensor_inline> tx(x, E2(k, 16)), tw(w, E2(32, k));
  constexpr auto desc = matmul2d_descriptor(16, 32, dynamic_length_v<int>, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto acc = op.get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
  op.run(tx, tw, acc);
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    const auto idx = acc.get_multidimensional_index(i);
    y[idx[1] * 32 + idx[0]] = acc[i];
  }
}

__kernel __attribute__((reqd_work_group_size(32, 1, 1))) void gemm_bf16_slices(
    __global bfloat* x, __global bfloat* w, __global float* y, uint k) {
  tensor<device bfloat, E2, tensor_inline> tx(x, E2(k, 16)), tw(w, E2(k, 16));
  constexpr auto desc =
      matmul2d_descriptor(16, 16, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto acc = op.get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
  for (uint k0 = 0; k0 + 64 <= k; k0 += 64) op.run(tx.slice<64, 16>(k0, 0), tw.slice<64, 16>(k0, 0), acc);
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    const auto idx = acc.get_multidimensional_index(i);
    y[idx[1] * 16 + idx[0]] = acc[i];
  }
}
