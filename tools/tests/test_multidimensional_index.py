#!/usr/bin/env python3
"""cooperative_tensor::get_multidimensional_index: ids[0] is the column and ids[1] the row of a thread's i-th element.

The kernels run on this machine, one call per lane, and check two things for every tile shape the emulation takes: over all
lanes each element of the tile is named exactly once, and the value matmul2d::run left in c[i] is the product at the place the
index names. A kernel that applies a bias, a scale or a mask through the index depends on both.

SPIR-V side: SPV_KHR_cooperative_matrix leaves the order of a matrix's components to the implementation, so an index never names
a matrix component. With 8-bit operands a kernel that uses it stays per lane: cases/coopmat_int8.cl compiles i8_scale_index
through the patched clspv, and it must not contain a cooperative matrix (test_coopmat_int8.py). With f32 or bfloat operands
the tile may be multiplied as a matrix and handed to the lanes through memory (test_coopmat_bf16_tile.py).

None of this is a GPU run. Needs CLANG and a C++ compiler.
"""
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_coopmat_epilogue as harness  # noqa: E402

# (name, M, N, K, simdgroups)
KERNELS = [
    ("one_band", 16, 16, 16, 1),
    ("bands_in_a_lane", 16, 64, 16, 1),
    ("rows32", 32, 32, 16, 1),
    ("rows8", 8, 16, 16, 1),
    ("group_bands2", 16, 64, 32, 2),
    ("group_rows2", 32, 32, 16, 2),
    ("group_rows4", 64, 64, 16, 4),
]

KERNEL = """
kernel void {name}(device float* a, device float* b, device float* d, device int* seen) {{
  typedef dextents<int, 2> E;
  tensor<device float, E, tensor_inline> ta(a, E({k}, {m})), tb(b, E({n}, {k}));
  constexpr auto desc = matmul2d_descriptor({m}, {n}, {k}, false, false, false);
  matmul2d<desc, {scope}> op;
  auto c = op.get_destination_cooperative_tensor<float, float, float>();
  op.run(ta, tb, c);
  for (ushort i = 0; i < c.get_capacity(); i++) {{
    auto ids = c.get_multidimensional_index(i);
    static_assert(metal::is_same<metal::remove_addrspace_t<decltype(ids)>, metal::array<int, 2>>::value, "array<index_type, rank>");
    if (!c.is_valid_element(i)) continue;
    const int at = ids[1] * {n} + ids[0];
    seen[at]++;
    d[at] = c[i];
  }}
}}
"""

DRIVER = r"""
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
typedef unsigned uint;
static uint lane, group;
uint get_sub_group_local_id() { return lane; }
uint get_sub_group_id() { return group; }
float fma(float a, float b, float c) { return std::fma((double)a, (double)b, (double)c); }
float exp(float x) { return std::exp((double)x); }
float fabs(float x) { return x < 0 ? -x : x; }
extern "C" {
@DECLS@
}
int main(int, char** argv) {
  static float a[1 << 13], b[1 << 13], d[1 << 13];
  static int seen[1 << 13];
  const int na = atoi(argv[2]), nb = atoi(argv[3]), nd = atoi(argv[4]);
  if (fread(a, 4, na, stdin) != (size_t)na || fread(b, 4, nb, stdin) != (size_t)nb) return 2;
  for (group = 0; group < (uint)atoi(argv[5]); group++)
    for (lane = 0; lane < 32; lane++) {
@CALLS@
    }
  for (int i = 0; i < (1 << 13); i++) if (i >= nd && seen[i]) return 3;
  for (int i = 0; i < nd; i++) printf("%d %.9g\n", seen[i], d[i]);
}
"""


class Index(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        source = "".join(KERNEL.format(
            name=name, m=m, n=n, k=k, scope="execution_simdgroup" if sg == 1 else f"execution_simdgroups<{sg}>")
            for name, m, n, k, sg in KERNELS)
        names = [k[0] for k in KERNELS]
        cls.exe = harness.build_shim(pathlib.Path(cls.dir.name), source, DRIVER.replace(
            "@DECLS@", "\n".join(f"void {n}(float*, float*, float*, int*);" for n in names)).replace(
            "@CALLS@", "\n".join(f'      if (!strcmp(argv[1], "{n}")) {n}(a, b, d, seen);' for n in names)),
            coopmat="-DM2V_MPP_COOPMAT_I8")["emulated"]  # float kernels: the 8-bit define leaves them per lane

    def test_every_element_is_named_once_and_holds_its_product(self):
        for name, m, n, k, sg in KERNELS:
            with self.subTest(kernel=name):
                a, b = harness.values(m * k, 11), harness.values(k * n, 12)
                r = subprocess.run([str(self.exe), name, str(len(a)), str(len(b)), str(m * n), str(sg)],
                                   input=struct.pack(f"<{len(a) + len(b)}f", *a, *b), capture_output=True, timeout=60)
                self.assertEqual(r.returncode, 0, r.stderr)
                seen, got = zip(*(line.split() for line in r.stdout.split(b"\n") if line))
                self.assertEqual([int(x) for x in seen], [1] * (m * n))
                want = harness.expected(a, b, None, None, None, m, n, k)
                self.assertEqual([float(x) for x in got], want)  # quarter-integers: exact in fp32


if __name__ == "__main__":
    unittest.main()
