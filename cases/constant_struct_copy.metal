// A struct copied out of `constant` memory.
//
// A kernel reads its arguments through `constant Args& args` and hands them to a helper that takes `Args` by value, or
// keeps one record of a `constant` table in a local: `const Segment seg = segs[row];`. Metal copies the struct. C++ for
// OpenCL has no copy constructor that reads `constant` memory, so the sweep driver wraps each such copy in the shim's
// m2v_constant_value() (sweep/constant_copy.py).
//
// One thread owns one row. The row's record names a run of x; the kernel sums it and writes four words:
//
//   word 0  the sum through `affine`, which takes the arguments and the row's record by value: two copies in one
//           call, of which clang reports the first, and the second once the first compiles
//   word 1  the sum through `weigh<0>`, which takes the arguments by value and copies the row's record itself
//   word 2  the sum through `weigh<1>`: the same two copies in a second instance of the template
//   word 3  the fields of the row's record and of a record of the program-scope table, packed: a field read from the
//           wrong offset shows here. The table's record is changed after the copy, which a copy allows.
//
// Written for this corpus from that description, not taken from another project. tools/tests/test_constant_struct_copy.py
// compiles and validates it and runs it on the CPU against a reference. A hardware runner is not included.
#include <metal_stdlib>
using namespace metal;

struct CopyArgs {
  uint rows;
  float scale;
  float bias[2];  // by the row's parity
};

struct Segment {
  uint first;    // the run's first element of x
  ushort count;  // elements in the run
  half gain;
};

constant Segment FIXED[2] = {{3u, 2, 0.5h}, {5u, 4, 4.0h}};

static float affine(CopyArgs a, Segment s, float v, uint row) {
  return v * a.scale + a.bias[row & 1u] + (float)s.first;
}

template <uint K>
static float weigh(CopyArgs a, constant Segment* segs, uint row, float v) {
  const Segment mine = segs[row];
  return v * (float)mine.gain + (float)((uint)mine.count + K) + a.bias[K];
}

kernel void constant_struct_copy(device const float* x [[buffer(0)]],
                                 device float* out [[buffer(1)]],
                                 constant CopyArgs& args [[buffer(2)]],
                                 constant Segment* segs [[buffer(3)]],
                                 uint row [[thread_position_in_grid]]) {
  if (row >= args.rows) return;
  const Segment seg = segs[row];
  Segment fixed = FIXED[row & 1u];
  fixed.count += seg.count;
  float sum = 0.0f;
  for (uint i = 0; i < (uint)seg.count; i++) sum += x[seg.first + i];
  out[row * 4u + 0u] = affine(args, segs[row], sum, row);
  out[row * 4u + 1u] = weigh<0u>(args, segs, row, sum);
  out[row * 4u + 2u] = weigh<1u>(args, segs, row, sum);
  out[row * 4u + 3u] = (float)(seg.first + (uint)seg.count * 64u + fixed.first * 1024u + (uint)fixed.count * 8192u) + (float)fixed.gain * 524288.0f;
}
