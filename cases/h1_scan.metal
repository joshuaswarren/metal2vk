// 1-bit Hadamard scan: the shortlist stage of a two-stage output head.
//
// Every row of a matrix and every query are rotated by the same Hadamard transform and reduced to one sign bit per
// dimension (bit d % 32 of word d / 32 is 1 when component d is negative). Reading a bit as +1 or -1, the inner product of
// two such vectors is dims - 2 * (number of differing bits), so a row costs one XOR and one popcount per 32 dimensions. The
// caller keeps the rows with the largest scores and rescores those exactly.
//
// Written from that description for this corpus, not taken from another project. tools/tests/test_h1_scan.py compiles and
// validates it and runs it on the CPU against a Hadamard reference. A hardware runner is not included.
#include <metal_stdlib>
using namespace metal;

struct H1Scan {
  uint rows;   // rows in codes
  uint words;  // 32-bit words in a row and in a query: dims / 32
};

// one thread per (row, query); scores is [queries, rows]
kernel void h1_scan(device const uint* codes [[buffer(0)]],
                    device const uint* queries [[buffer(1)]],
                    device int* scores [[buffer(2)]],
                    constant H1Scan& p [[buffer(3)]],
                    uint2 tid [[thread_position_in_grid]]) {
  if (tid.x >= p.rows) return;
  device const uint* row = codes + tid.x * p.words;
  device const uint* query = queries + tid.y * p.words;
  uint4 differ4 = uint4(0u);
  uint i = 0u;
  for (; i + 4u <= p.words; i += 4u) {
    const uint4 r = uint4(row[i], row[i + 1u], row[i + 2u], row[i + 3u]);
    const uint4 q = uint4(query[i], query[i + 1u], query[i + 2u], query[i + 3u]);
    differ4 += metal::popcount(r ^ q);
  }
  uint differ = differ4.x + differ4.y + differ4.z + differ4.w;
  for (; i < p.words; i++) differ += popcount(row[i] ^ query[i]);
  scores[tid.y * p.rows + tid.x] = int(p.words * 32u) - 2 * int(differ);
}
