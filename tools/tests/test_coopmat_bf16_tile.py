#!/usr/bin/env python3
"""matmul2d into a cooperative tensor: bfloat or f32 tensor operands and a K known only at run time.

  Shim      MetalPerformancePrimitives.h compiled for this machine and run. The cooperative-matrix path (the builtins are
            defined by the driver below) and the per-lane emulation are both compared with a reference, on slices of larger
            tensors, on tiles that cross their edge, for K below, on and between multiples of 16, and for a K that only
            the static extents of a slice give.
  EndToEnd  clang -> patched clspv -> spirv-val on cases/coopmat_bf16_tile.cl, and how the tile reaches the lanes. Needs CLANG,
            OPT and CLSPV, and a spirv-val that knows SPV_KHR_bfloat16.

None of this is a GPU run. The harness and its tool lookup are test_coopmat_epilogue.py's.
"""
import itertools
import math
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import test_coopmat_epilogue as harness  # noqa: E402

# (name, M, N, K or None for run-time, transposeA, transposeB, accumulate, element, address space, simdgroups)
KERNELS = [
    ("bf16_x4", 64, 64, None, 0, 1, 0, "bfloat", "device", 4),         # the two tile shapes of qwen4/bf16_nax.metal
    ("bf16_x4_wide", 64, 128, None, 0, 1, 0, "bfloat", "device", 4),
    ("bf16_ta_acc", 32, 16, None, 1, 0, 1, "bfloat", "device", 1),     # one simdgroup, 32 rows
    ("bf16_tg_static", 16, 16, 32, 1, 1, 0, "bfloat", "threadgroup", 1),
    ("f32_bands2_acc", 16, 64, None, 0, 1, 1, "float", "device", 2),   # one 16-row tile: a column band per simdgroup
    ("f32_tg", 16, 32, None, 0, 0, 0, "float", "threadgroup", 1),
]

# (kernel, K, rows of A's slice): operands sliced with static extents, slice<E0, E1>(x, y), as the Qwen4 dense kernels walk
# K. The tensors hold more than K columns, so the run-time K has to come from the slice. The last kernel's slice of A has
# half the rows of the tile: the other half lies past its edge, whatever the tensor holds there.
STATIC = [
    (("bf16_x4_slices", 64, 64, None, 0, 1, 0, "bfloat", "device", 4), 32, 64),
    (("bf16_ta_acc_slices", 32, 16, None, 1, 0, 1, "bfloat", "device", 1), 48, 32),
    (("f32_tg_slices", 16, 32, None, 0, 0, 0, "float", "threadgroup", 1), 16, 16),
    (("f32_short_slices", 32, 16, None, 0, 0, 0, "float", "device", 1), 16, 16),
]

# a and b hold rows x k and k x n; the op computes the M x N tile whose corner is (m0, n0)
KERNEL = """
kernel void {name}({space} {elem}* a, {space} {elem}* b, device float* d, int rows, int n, int k, int m0, int n0) {{
  typedef dextents<int, 2> E;
  tensor<{space} {elem}, E, tensor_inline> ta(a, {ea}), tb(b, {eb});
  constexpr auto desc = matmul2d_descriptor({m}, {n}, {k}, {ta}, {tb}, false, matmul2d_descriptor::mode::{mode});
  matmul2d<desc, {scope}> op;
  auto sa = ta.slice{sa};
  auto sb = tb.slice{sb};
  auto c = op.get_destination_cooperative_tensor<decltype(sa), decltype(sb), float>();
  for (ushort i = 0; i < c.get_capacity(); ++i) {{
    const auto idx = c.get_multidimensional_index(i);
    c[i] = d[idx[1] * {n} + idx[0]];
  }}
  op.run(sa, sb, c);
  for (ushort i = 0; i < c.get_capacity(); ++i) {{
    const auto idx = c.get_multidimensional_index(i);
    d[idx[1] * {n} + idx[0]] = c[i];
  }}
}}
"""


def slices(ta, tb, ks, ms):
    """The slice arguments of A and B. With a static K the extents are static: K and ms rows for A, K and what is left for B."""
    if ks is None:
        return ("(m0, 0)" if ta else "(0, m0)"), ("(0, n0)" if tb else "(n0, 0)")
    return ((f"<{ms}, {ks}>(m0, 0)" if ta else f"<{ks}, {ms}>(0, m0)"),
            (f"<{ks}, dynamic_extent>(0, n0)" if tb else f"<dynamic_extent, {ks}>(n0, 0)"))


def kernel_source():
    src = []
    for (name, m, n, k, ta, tb, acc, elem, space, sg), ks, ms in [(kernel, None, None) for kernel in KERNELS] + STATIC:
        sa, sb = slices(ta, tb, ks, ms)
        src.append(KERNEL.format(
            name=name, m=m, n=n, k="dynamic_length_v<int>" if k is None else k, elem=elem, space=space,
            ta="true" if ta else "false", tb="true" if tb else "false", mode="multiply_accumulate" if acc else "multiply",
            ea="E(rows, k)" if ta else "E(k, rows)", eb="E(k, n)" if tb else "E(n, k)", sa=sa, sb=sb,
            scope="execution_simdgroup" if sg == 1 else f"execution_simdgroups<{sg}>"))
    return "\n".join(src)


# The epilogue suite's builtins up to its own kernel declarations, then the ones only this path calls. Every lane runs the
# whole kernel by itself here, so each repeats its simdgroup's tiles and reads back its own copy: this checks the arithmetic
# and the indexing, not the synchronization, which EndToEnd looks for in the SPIR-V.
DRIVER = harness.DRIVER.split("@DECLS@")[0] + r"""
static float shared[1024];
static int subgroups;
static float widen(unsigned short v) { uint u = (uint)v << 16; float f; std::memcpy(&f, &u, 4); return f; }
void m2v_cm16_mma_bf16(const unsigned short* a, uint la, const unsigned short* b, uint lb, uint fl) {
  EACH for (int k = 0; k < 16; k++)
    T[r][c] += widen(fl & 1 ? a[k * la + r] : a[r * la + k]) * widen(fl & 2 ? b[c * lb + k] : b[k * lb + c]);
}
void m2v_cm16_mma_tg(const float* a, uint la, const float* b, uint lb, uint fl) { m2v_cm16_mma(a, la, b, lb, fl); }
void m2v_cm16_mma_bf16_tg(const unsigned short* a, uint la, const unsigned short* b, uint lb, uint fl) {
  m2v_cm16_mma_bf16(a, la, b, lb, fl);
}
void m2v_cm16_share(uint at, uint size) {
  // the simdgroups run at the same time on a GPU: two of them in one part of the array would race
  if (at != 256 * group || at + 256 > size || size > 1024) {
    std::fprintf(stderr, "simdgroup %u shared a tile at %u of %u\n", group, at, size);
    std::exit(4);
  }
  tiles++;
  for (float& f : shared) f = NAN;  // a lane that reads another simdgroup's part gets this
  EACH shared[at + r * 16 + c] = T[r][c];
}
float m2v_cm16_shared(uint i) { return shared[i]; }
@DECLS@
}
uint get_num_sub_groups() { return subgroups; }
int main(int argc, char** v) {
  static char a[1 << 20], b[1 << 20], d[1 << 16];
  char* in[3] = {a, b, d};
  int n[3], p[5];
  for (int i = 0; i < 3; i++) { n[i] = atoi(v[2 + i]); if (fread(in[i], 1, n[i], stdin) != (size_t)n[i]) return 2; }
  const int groups = atoi(v[5]);
  subgroups = atoi(v[6]);
  for (int i = 0; i < 5; i++) p[i] = atoi(v[7 + i]);
  for (group = 0; group < (uint)groups; group++)
    for (lane = 0; lane < 32; lane++) {
@CALLS@
    }
  printf("%d\n", tiles / 32);
  for (int i = 0; i < n[2] / 4; i++) printf("%.9g\n", ((float*)d)[i]);
}
"""


def real_bfloat():
    """clang 20+ has a real __bf16. Before that the shim's bfloat is a struct, which a matrix load cannot point to."""
    r = subprocess.run([harness.tool("CLANG", "clang"), "-dumpversion"], capture_output=True, text=True, check=True)
    return int(r.stdout.split(".")[0]) >= 20


def pack(xs, elem):
    if elem == "float":
        return struct.pack(f"<{len(xs)}f", *xs)
    return b"".join(struct.pack("<f", x)[2:] for x in xs)  # the values are exact in bfloat: its bits are f32's upper half


class Shim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.real_bfloat = real_bfloat()
        names = [k[0] for k in KERNELS] + [k[0] for k, _, _ in STATIC]
        cls.exe = harness.build_shim(pathlib.Path(cls.dir.name), kernel_source(), DRIVER.replace(
            "@DECLS@", "\n".join(f"void {n}(void*, void*, void*, int, int, int, int, int);" for n in names)).replace(
            "@CALLS@", "\n".join(f'      if (!strcmp(v[1], "{n}")) {n}(a, b, d, p[0], p[1], p[2], p[3], p[4]);'
                                 for n in names)))

    def check(self, path, kernel, rows, cols, k, m0, n0, subgroups=None, ks=None, ms=None):
        """The tensors have rows x k and k x cols elements. Slices with static extents show the op ks of the k columns and
        ms rows of A from m0."""
        name, m, n, fixed_k, ta, tb, acc, elem, _, sg = kernel
        if fixed_k:
            k = fixed_k
        used = ks or k
        seen = min(rows, m0 + ms) if ms else rows
        with self.subTest(path=path, kernel=name, rows=rows, cols=cols, k=k, m0=m0, n0=n0, subgroups=subgroups):
            a, b, d = harness.values(rows * k, 1), harness.values(k * cols, 2), harness.values(m * n, 3)
            # NaN past the end: a product that read beyond the tensors shows
            pad = [math.nan] * (128 * max(k, rows, cols))
            sa = [a[r * k + i] for i in range(k) for r in range(rows)] if ta else a
            sb = [b[i * cols + c] for c in range(cols) for i in range(k)] if tb else b
            raw = pack(sa + pad, elem), pack(sb + pad, elem), pack(d, "float")
            r = subprocess.run([str(self.exe[path]), name, *(str(len(x)) for x in raw), str(sg), str(subgroups or sg),
                                *(str(x) for x in (rows, cols, k, m0, n0))],
                               input=b"".join(raw), capture_output=True, timeout=60, check=False)
            self.assertEqual(r.returncode, 0, r.stderr)
            tiles, *got = r.stdout.split()
            whole = sum(m0 + r0 + 16 <= seen and n0 + c0 + 16 <= cols for r0 in range(0, m, 16) for c0 in range(0, n, 16))
            tiled = path == "coopmat" and (elem == "float" or self.real_bfloat)
            self.assertEqual(int(tiles), whole if tiled and used >= 16 and (subgroups or sg) == sg else 0)
            wrong = []
            for r0, c0 in itertools.product(range(m), range(n)):
                inside = m0 + r0 < seen and n0 + c0 < cols
                if not tiled and not inside:
                    continue  # the emulation reads past the edge; kernels drop these elements
                want = (d[r0 * n + c0] if acc else 0.0) + (sum(
                    a[(m0 + r0) * k + i] * b[i * cols + n0 + c0] for i in range(used)) if inside else 0.0)
                if float(got[r0 * n + c0]) != want:
                    wrong.append((r0, c0, float(got[r0 * n + c0]), want))
            self.assertEqual(wrong[:3], [], f"{len(wrong)} wrong elements (row, column, got, want)")

    def test_both_paths_match_the_reference(self):
        for path, kernel in itertools.product(("coopmat", "emulated"), KERNELS):
            m, n = kernel[1:3]
            for k in (16, 48, 40, 7):
                self.check(path, kernel, m, n, k, 0, 0)
            self.check(path, kernel, m + 32, n + 16, 40, 32, 16)            # an interior tile of larger tensors
            self.check(path, kernel, m + 32 - 5, n + 16 - 9, 40, 32, 16)    # a tile over both edges
            self.check(path, kernel, 32 + 3, 16 + 2, 40, 32, 16)            # a tile with only a corner inside

    def test_static_extents_of_a_slice_give_k(self):
        for path, (kernel, ks, ms) in itertools.product(("coopmat", "emulated"), STATIC):
            m, n = kernel[1:3]
            self.check(path, kernel, m, n, ks + 24, 0, 0, ks=ks, ms=ms)
            self.check(path, kernel, m + 32, n + 16, ks + 24, 32, 16, ks=ks, ms=ms)  # an interior tile of larger tensors

    def test_a_threadgroup_of_more_simdgroups_declines_the_matrix_path(self):
        for kernel in KERNELS:
            self.check("coopmat", kernel, kernel[1], kernel[2], 32, 0, 0, subgroups=kernel[-1] + 1)


# Metal source as a Metal 4 kernel ships: the sweep's translator has to see past the version guard
GUARDED = """
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
[[kernel, max_total_threads_per_threadgroup(32)]] void guarded(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]],
    constant uint& k [[buffer(3)]]) {
  using namespace mpp::tensor_ops;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a(const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(k), 16));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> b(const_cast<device bfloat*>(W), dextents<int32_t, 2>(int(k), 16));
  constexpr auto desc = matmul2d_descriptor(16, 16, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  op.run(a, b, c);
  for (ushort i = 0; i < c.get_capacity(); ++i) {
    const auto idx = c.get_multidimensional_index(i);
    Y[idx[1] * 16 + idx[0]] = bfloat(c[i]);
  }
}
#endif
"""


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not real_bfloat():
            raise unittest.SkipTest("the bfloat kernels take the matrix path on clang 20+ only")
        with tempfile.TemporaryDirectory() as td:
            cls.text = harness.compile_case(td, "coopmat_bf16_tile")

    def body(self, name):
        fn = re.search(rf'OpEntryPoint GLCompute (%\S+) "{name}"', self.text).group(1)
        return self.text.split(f"{fn} = OpFunction ")[1].split("OpFunctionEnd")[0]

    def test_operands_load_as_their_own_type_and_the_tile_stays_f32(self):
        bf16 = re.search(r"(%\S+) = OpTypeFloat 16 BFloat16KHR", self.text).group(1)
        self.assertIn('OpExtension "SPV_KHR_bfloat16"', self.text)
        self.assertIn("OpCapability BFloat16CooperativeMatrixKHR", self.text)
        matrix = {(t, use): i for i, t, use in re.findall(
            r"(%\S+) = OpTypeCooperativeMatrixKHR (%\S+) %uint_3 %uint_16 %uint_16 %uint_([012])\n", self.text)}
        for name, elem in (("gemm_bf16_x4", bf16), ("gemm_bf16_tg", bf16), ("gemm_f32_rt", "%float"),
                           ("gemm_bf16_slices", bf16)):
            with self.subTest(kernel=name):
                body = self.body(name)
                self.assertEqual(re.findall(r"OpCooperativeMatrixLoadKHR (%\S+) ", body),
                                 [matrix[elem, "0"], matrix[elem, "1"]] * (len(re.findall("MulAddKHR", body))))
                self.assertRegex(body, rf"OpCooperativeMatrixMulAddKHR {matrix['%float', '2']} ")

    def test_the_tile_is_made_available_and_visible_to_the_lanes(self):
        for name in ("gemm_bf16_x4", "gemm_bf16_tg", "gemm_f32_rt", "gemm_bf16_slices"):
            with self.subTest(kernel=name):
                body = self.body(name)
                barrier = r" *OpControlBarrier %uint_3 %uint_3 %uint_264\n"  # Subgroup; AcquireRelease | WorkgroupMemory
                # barrier (the last tile was read), store, barrier, in this order and with nothing but the address between
                share = (barrier + r"(?: *%\S+ = Op(?:AccessChain|Load) .*\n)*"
                         r" *OpCooperativeMatrixStoreKHR .* MakePointerAvailable\|NonPrivatePointer %uint_3\n" + barrier)
                shares = len(re.findall(share, body))
                self.assertGreater(shares, 0)
                self.assertEqual(body.count("OpCooperativeMatrixStoreKHR"), shares)
                self.assertRegex(body, r"OpLoad %float %\S+ MakePointerVisible\|NonPrivatePointer %uint_3\n")

    def test_a_metal_4_guarded_kernel_compiles_through_the_cli(self):
        env = dict(os.environ, M2V_DEFS="-D__METAL_VERSION__=400 -DM2V_MPP_COOPMAT")
        for var, name in (("CLANG", "clang"), ("OPT", "opt"), ("CLSPV", "clspv"), ("SPIRV_VAL", "spirv-val"),
                          ("SPIRV_DIS", "spirv-dis")):
            env[var] = harness.tool(var, name)
        with tempfile.TemporaryDirectory() as td:
            # a packaged SPIRV-Tools too old for bfloat16 comes first on PATH: the variables must win
            for name in ("spirv-val", "spirv-dis"):
                old = pathlib.Path(td) / "old" / name
                old.parent.mkdir(exist_ok=True)
                old.write_text("#!/bin/sh\necho 'error: Invalid capability operand: 5116' >&2\nexit 1\n")
                old.chmod(0o755)
            env["PATH"] = os.pathsep.join([str(pathlib.Path(td) / "old"), env["PATH"]])
            # m2v-compile reads every file under the kernel's directory and its parent: keep both inside td, not /tmp itself
            src, out = pathlib.Path(td) / "tree/kernels/guarded.metal", pathlib.Path(td) / "out"
            src.parent.mkdir(parents=True)
            src.write_text(GUARDED)
            r = subprocess.run([sys.executable, str(harness.ROOT / "tools/m2v-compile"), "--msl", str(src), "--out", str(out),
                                "--cache", str(pathlib.Path(td) / "cache")],
                               env=env, capture_output=True, text=True, timeout=300, check=False)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            spv = next(out.rglob("*.spv"))
            text = subprocess.run([harness.tool("SPIRV_DIS", "spirv-dis"), "--no-color", str(spv)],
                                  capture_output=True, text=True, check=True).stdout
        self.assertIn("BFloat16KHR", text)
        self.assertIn("OpCooperativeMatrixMulAddKHR", text)

    def test_the_shared_array_has_one_tile_per_simdgroup(self):
        size = re.search(r"= OpTypeArray %float (%uint_\d+)\n", self.text).group(1)
        self.assertEqual(size, "%uint_1024")  # the four simdgroups of gemm_bf16_x4, the largest request of the module


if __name__ == "__main__":
    unittest.main()
