// A threadgroup array declared inside a block, with a size that a template argument decides.
//
// TensorFold's dense NAX kernels run NSG simdgroups a threadgroup. Each simdgroup sums its own share of a row; the
// simdgroups after the first leave their sums in a threadgroup array, and the first adds them up after a barrier. The
// array is declared where it is used, inside the branch that only NSG > 1 takes, and its size is written with the
// template argument: `(NSG - 1) * 32`. For NSG = 1 that is an array of no elements in a branch that is never taken,
// which Metal accepts.
//
// OpenCL allows a threadgroup (`__local`) variable only at the top of a kernel, and no array of no elements anywhere.
// The sweep driver moves the declaration to the top of the kernel, and gives the empty array one element that nothing
// reads.
//
// Written for this corpus from that description, not taken from another project. tools/tests/test_threadgroup_block.py
// compiles and validates both instances. A hardware runner is not included.
#include <metal_stdlib>
using namespace metal;

template <uint NSG>
[[kernel]] void tg_block_sum(device const float* x [[buffer(0)]],  // NSG * 32 a threadgroup
                             device float* out [[buffer(1)]],      // 32 a threadgroup
                             uint tg [[threadgroup_position_in_grid]],
                             uint sgi [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  float sum = x[(tg * NSG + sgi) * 32u + lane];
  if constexpr (NSG > 1) {
    threadgroup float part[(NSG - 1) * 32];
    if (sgi > 0u) {
      part[(sgi - 1u) * 32u + lane] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
      for (uint g = 1u; g < NSG; ++g) {
        sum += part[(g - 1u) * 32u + lane];
      }
    }
  }
  if (sgi == 0u) {
    out[tg * 32u + lane] = sum;
  }
}

template [[host_name("tg_block_sum_s1")]] kernel void tg_block_sum<1>(device const float*, device float*, uint, uint, uint);
template [[host_name("tg_block_sum_s4")]] kernel void tg_block_sum<4>(device const float*, device float*, uint, uint, uint);
