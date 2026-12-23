// Case 10 (int8 matmul2d): 8-bit operands into int32 through mpp::tensor_ops, compiled with M2V_DEFS=-DM2V_MPP_COOPMAT_I8 so
// each 16x16 tile stays in one cooperative matrix (docs/coopmat-shapes.md). The first three kernels take that path.
//   i8_group128_acc  int8, one simdgroup, 16x32 tile, K = 128 (one weight-quantization group), B stored [N, K], accumulate
//   u8_rows_x2       uint8, 32x16 over two simdgroups, one 16-row slab each
//   i8_acc_tg        int8 threadgroup operands, accumulate
//   i8_scale_index   int8 into a cooperative tensor, then a per-row and per-column scale found through
//                    get_multidimensional_index: SPV_KHR_cooperative_matrix cannot name a component's (row, column), so
//                    cooperative-tensor destinations keep the per-lane path, whose layout the shim defines
#include "metal_stdlib"
#include "MetalPerformancePrimitives/MetalPerformancePrimitives.h"
using namespace metal;
using namespace mpp::tensor_ops;

typedef dextents<int, 2> E2;

__kernel __attribute__((reqd_work_group_size(32, 1, 1))) void i8_group128_acc(
    __global char* x, __global char* w, __global int* y) {
  tensor<device char, E2, tensor_inline> tx(x, E2(128, 16)), tw(w, E2(128, 32));
  tensor<device int, E2, tensor_inline> ty(y, E2(32, 16));
  constexpr auto desc = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  op.run(tx, tw, ty);
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1))) void u8_rows_x2(
    __global uchar* x, __global uchar* w, __global int* y) {
  tensor<device uchar, E2, tensor_inline> tx(x, E2(32, 32)), tw(w, E2(16, 32));
  tensor<device int, E2, tensor_inline> ty(y, E2(16, 32));
  constexpr auto desc = matmul2d_descriptor(32, 16, 32, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<2>> op;
  op.run(tx, tw, ty);
}

__kernel __attribute__((reqd_work_group_size(32, 1, 1))) void i8_acc_tg(
    __global const char* x, __global const char* w, __global int* y) {
  __local char tgx[256], tgw[256];
  __local int tgy[256];
  const uint lane = get_local_id(0);
  for (uint i = lane; i < 256; i += 32) {
    tgx[i] = x[i];
    tgw[i] = w[i];
    tgy[i] = y[i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  tensor<threadgroup char, E2, tensor_inline> tx(tgx, E2(16, 16)), tw(tgw, E2(16, 16));
  tensor<threadgroup int, E2, tensor_inline> ty(tgy, E2(16, 16));
  constexpr auto desc = matmul2d_descriptor(16, 16, 16, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  op.run(tx, tw, ty);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint i = lane; i < 256; i += 32) y[i] = tgy[i];
}

__kernel __attribute__((reqd_work_group_size(32, 1, 1))) void i8_scale_index(
    __global char* x, __global char* w, __global const float* row_scale, __global const float* col_scale, __global float* y) {
  tensor<device char, E2, tensor_inline> tx(x, E2(128, 16)), tw(w, E2(128, 32));
  constexpr auto desc = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto product = op.get_destination_cooperative_tensor<char, char, int>();
  op.run(tx, tw, product);
  for (ushort i = 0; i < product.get_capacity(); i++) {
    if (!product.is_valid_element(i)) continue;
    const auto at = product.get_multidimensional_index(i);  // at[0] = column, at[1] = row
    y[at[1] * 32 + at[0]] = (float)product[i] * row_scale[at[1]] * col_scale[at[0]];
  }
}
