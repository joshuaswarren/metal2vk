// Case 8 (1x1 convolution2d): mpp::tensor_ops::convolution2d with Cin != Cout, compiled with M2V_DEFS=-DM2V_MPP_COOPMAT
// (docs/coopmat-shapes.md). Activations are NHWC rows of Cin, weights HWIO rows of Cout.
//   conv_32_to_16      device operands, literal shape: two input-channel blocks into one output block
//   conv_16_to_32_tg   threadgroup operands from offset 0, literal shape: one input block into two output blocks
//   conv_runtime       channel counts, row strides and mode known only at run time
#include "metal_stdlib"
#include "MetalPerformancePrimitives/MetalPerformancePrimitives.h"
using namespace metal;
using namespace mpp::tensor_ops;

typedef dextents<int, 2> E;
typedef tensor<device float, E, tensor_inline> DevT;
typedef tensor<threadgroup float, E, tensor_inline> TgT;
typedef convolution2d_descriptor Desc;

__kernel __attribute__((reqd_work_group_size(32, 1, 1))) void conv_32_to_16(
    __global float* x, __global float* w, __global float* y) {
  DevT tx(x, E(32, 16)), tw(w, E(16, 32)), ty(y, E(16, 16));
  convolution2d<execution_simdgroup> op(Desc(1, 1));
  op.run(tx, tw, ty);
}

__kernel __attribute__((reqd_work_group_size(32, 1, 1))) void conv_16_to_32_tg(
    __global const float* x, __global const float* w, __global float* y) {
  __local float tgx[256], tgw[512], tgy[512];
  const uint lane = get_local_id(0);
  for (uint i = lane; i < 256; i += 32) tgx[i] = x[i];
  for (uint i = lane; i < 512; i += 32) tgw[i] = w[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  TgT tx(tgx, E(16, 16)), tw(tgw, E(32, 16)), ty(tgy, E(32, 16));
  convolution2d<execution_simdgroup> op(Desc(1, 1));
  op.run(tx, tw, ty);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint i = lane; i < 512; i += 32) y[i] = tgy[i];
}

__kernel __attribute__((reqd_work_group_size(32, 1, 1))) void conv_runtime(
    __global float* x, __global float* w, __global float* y, int cin, int cout, int ldx, int ldw, int ldy, int accumulate) {
  DevT tx(x, E(cin, 16), E(1, ldx)), tw(w, E(cout, cin), E(1, ldw)), ty(y, E(cout, 16), E(1, ldy));
  convolution2d<execution_simdgroup> op(
      Desc(1, 1, 1, 1, 1, 1, 1, false, accumulate ? Desc::mode::multiply_accumulate : Desc::mode::multiply));
  op.run(tx, tw, ty);
}
