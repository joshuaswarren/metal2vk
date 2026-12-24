// One 16x16 matrix product through tensors whose extents are written in the type (`extents<int, 48, 32>`), and the same product through
// dextents. tools/tests/test_layouts.py runs both on the CPU against a reference and compiles them to SPIR-V.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

template <typename EA, typename EB, typename ED>
METAL_FUNC void product(device float* a, device float* b, device float* d, EA ea, EB eb, ED ed) {
  constexpr auto desc = matmul2d_descriptor(16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device float, EA, tensor_inline> ta(a, ea);
  tensor<device float, EB, tensor_inline> tb(b, eb);
  tensor<device float, ED, tensor_inline> td(d, ed);
  // a slice starts at (column, row), and its rows are as far apart as the tensor's
  auto sa = ta.slice(16, 8);
  auto sb = tb.slice(4, 32);
  auto sd = td.slice(8, 20);
  static_assert(is_same_v<remove_addrspace_t<decltype(sa)>, tensor<device float, dextents<int, 2>, tensor_inline>>, "a slice has the extents left");
  op.run(sa, sb, sd);
}

kernel void static_extents(device float* a [[buffer(0)]], device float* b [[buffer(1)]], device float* d [[buffer(2)]]) {
  product(a, b, d, extents<int, 48, 32>(), extents<int, 20, 48>(), extents<int, 24, 40>());
}

kernel void dynamic_extents(device float* a [[buffer(0)]], device float* b [[buffer(1)]], device float* d [[buffer(2)]]) {
  product(a, b, d, dextents<int, 2>(48, 32), dextents<int, 2>(20, 48), dextents<int, 2>(24, 40));
}
