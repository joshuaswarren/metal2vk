// Device coherence: threadgroups hand their results to the one that arrives last.
//
// Each threadgroup sums one row of x and stores the sum in `sums`. A counter tells a threadgroup whether it is the last
// to arrive; that one reads every row sum, written by the other threadgroups, and stores the total. Two things make that
// read defined:
//
//   coherent(device)     on the buffer: by default device memory is coherent only within a threadgroup.
//   atomic_thread_fence  with thread_scope_device, around the counter: it orders this thread's writes and reads against
//                        the threads of the other threadgroups. A fence does not wait for anyone. Thread 0 takes the
//                        first one alone, and only the last threadgroup takes the second.
//
// The host binds one buffer twice: `sums` to write a row sum, `seen` to read them all. So the kernel only writes through
// one argument and only reads through the other, and neither access alone shows that the buffer is shared.
//
// Written for this corpus from that description, not taken from another project. tools/tests/test_coherent_device.py
// compiles and validates it and runs it on the CPU against a reference. A hardware runner is not included.
#include <metal_stdlib>
using namespace metal;

struct HandoffArgs {
  uint groups;  // threadgroups in the dispatch
  uint width;   // values in a row
};

// every row sum, read by the last threadgroup
inline float handoff_total(const coherent(device) device float* seen, uint groups) {
  float total = 0.0f;
  for (uint g = 0u; g < groups; g++) total += seen[g];
  return total;
}

[[max_total_threads_per_threadgroup(8)]]
kernel void coherent_handoff(
    const device float* x                 [[buffer(0)]],
    uint tg                               [[threadgroup_position_in_grid]],
    coherent(device) device float* sums   [[buffer(1)]],
    device float* total                   [[buffer(2)]],
    device atomic_uint* arrived           [[buffer(3)]],
    constant HandoffArgs& a               [[buffer(4)]],
    const coherent(device) device float* seen [[buffer(5)]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint threads                          [[threads_per_threadgroup]]
) {
  threadgroup float part[8];
  threadgroup uint last;

  // each thread sums its share of the row
  float mine = 0.0f;
  for (uint i = tid; i < a.width; i += threads) mine += x[tg * a.width + i];
  part[tid] = mine;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float row = 0.0f;
    for (uint t = 0u; t < threads; t++) row += part[t];
    sums[tg] = row;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint before = atomic_fetch_add_explicit(arrived, 1u, memory_order_relaxed);
    last = (before + 1u == a.groups) ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (last == 0u) return;

  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  if (tid == 0u) {
    total[0] = handoff_total(seen, a.groups);
    atomic_store_explicit(arrived, 0u, memory_order_relaxed);
  }
}

// A fence of each scope, one after another. The first orders the thread against itself, which is nothing. The fourth
// leaves the scope out: the default is the device. The last names no memory, which is nothing again.
kernel void fence_scopes(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
  out[tid] = 1u;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_thread);
  out[tid] += 1u;
  atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_simdgroup);
  out[tid] += 1u;
  atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup);
  out[tid] += 1u;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);
  out[tid] += 1u;
  atomic_thread_fence(mem_flags::mem_none, memory_order_seq_cst, thread_scope_device);
  out[tid] += 1u;
}
