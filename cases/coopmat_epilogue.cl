// Case 7 (matmul2d + epilogue): Linear-layer tiles through mpp::tensor_ops, compiled with M2V_DEFS=-DM2V_MPP_COOPMAT so the
// product, the bias and the activation stay in one cooperative matrix per 16x16 tile (docs/coopmat-shapes.md). B is stored
// [N, K], the nn.Linear weight layout; tensors use the default packed strides, as the Qwen4 NAX kernels build them.
//   linear_silu      one simdgroup, 16x32 tile, K = 64, bias + SiLU
//   gate_silu_x4     the Qwen4 bf16_nax tile shape in f32: 64x64 over four simdgroups, a runtime tile origin, SiLU
//   linear_acc_tg    threadgroup operands, accumulate, bias and no activation
//   plain_run        matmul2d::run without an epilogue, device operands then threadgroup ones
#include "metal_stdlib"
#include "MetalPerformancePrimitives/MetalPerformancePrimitives.h"
using namespace metal;
using namespace mpp::tensor_ops;

typedef tensor<device float, dextents<int, 2>, tensor_inline> DevT;
typedef tensor<threadgroup float, dextents<int, 2>, tensor_inline> TgT;

__kernel __attribute__((reqd_work_group_size(32, 1, 1))) void linear_silu(
    __global float* x, __global float* w, __global float* y, __global const float* bias) {
  DevT tx(x, dextents<int, 2>(64, 16)), tw(w, dextents<int, 2>(64, 32)), ty(y, dextents<int, 2>(32, 16));
  constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  op.m2v_run_epilogue(tx, tw, ty, bias, m2v_epilogue::silu{});
}

__kernel __attribute__((reqd_work_group_size(128, 1, 1))) void gate_silu_x4(
    __global float* x, __global float* w, __global float* y, uint rows, uint n) {
  const int m0 = (int)get_group_id(1) * 64, n0 = (int)get_group_id(0) * 64;
  DevT tx(x, dextents<int, 2>(64, (int)rows)), tw(w, dextents<int, 2>(64, (int)n)), ty(y, dextents<int, 2>((int)n, (int)rows));
  constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto sy = ty.slice(n0, m0);
  op.m2v_run_epilogue(tx.slice(0, m0), tw.slice(0, n0), sy, m2v_epilogue::no_bias{}, m2v_epilogue::silu{});
}

__kernel __attribute__((reqd_work_group_size(32, 1, 1))) void linear_acc_tg(
    __global const float* x, __global const float* w, __global float* y, __global const float* bias) {
  __local float tgx[256], tgw[256], tgy[256];
  const uint lane = get_local_id(0);
  for (uint i = lane; i < 256; i += 32) {
    tgx[i] = x[i];
    tgw[i] = w[i];
    tgy[i] = y[i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  TgT tx(tgx, dextents<int, 2>(16, 16)), tw(tgw, dextents<int, 2>(16, 16)), ty(tgy, dextents<int, 2>(16, 16));
  constexpr auto desc = matmul2d_descriptor(16, 16, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  op.m2v_run_epilogue(tx, tw, ty, bias, m2v_epilogue::identity{});
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint i = lane; i < 256; i += 32) y[i] = tgy[i];
}

__kernel __attribute__((reqd_work_group_size(32, 1, 1))) void plain_run(
    __global float* x, __global float* w, __global float* y) {
  __local float tgx[256], tgy[256];
  const uint lane = get_local_id(0);
  constexpr auto desc = matmul2d_descriptor(16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  const dextents<int, 2> e(16, 16);
  DevT tx(x, e), tw(w, e), ty(y, e);
  op.run(tx, tw, ty);
  for (uint i = lane; i < 256; i += 32) tgx[i] = x[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  TgT sx(tgx, e), sy(tgy, e);
  op.run(sx, sx, sy);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint i = lane; i < 256; i += 32) y[256 + i] = tgy[i];
}
