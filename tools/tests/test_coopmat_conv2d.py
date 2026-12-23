#!/usr/bin/env python3
"""convolution2d -> SPV_KHR_cooperative_matrix lowering checks.

Every emitted 1x1 f32 module must be spirv-val clean (Vulkan 1.3), and its spirv-dis text must
carry the cooperative-matrix instructions, capability and extension. spirv-as round-trips each
disassembly, and a small interpreter runs each module against a reference. Shim compiles
convolution2d::run for this machine and runs both of its paths, with Cin != Cout and padded rows.
EndToEnd compiles cases/coopmat_conv2d.cl through the patched clspv. Tool paths: SPIRV_VAL /
SPIRV_DIS / SPIRV_AS / CLANG / OPT / CLSPV, else PATH.

Compiler-side evidence only: none of this says a device runs it. A validator that does not know capability 6022
(CooperativeMatrixKHR) skips rather than failing the suite; Debian 12's spirv-tools 2023.1 is
that validator. CI should point SPIRV_VAL at a build that accepts the extension.
"""
import itertools
import math
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import m2v_conv2d
import test_coopmat_epilogue as harness


def tool(env, name):
    p = os.environ.get(env) or shutil.which(name)
    if not p:
        raise unittest.SkipTest(f"{name} not found (set {env} or add it to PATH)")
    return p


class Emit(unittest.TestCase):
    def test_rejects_unsupported_channel_counts(self):
        for bad in ({"cin": 8}, {"cout": 8}, {"cin": 64}, {"cout": 48}):
            with self.subTest(**bad):
                with self.assertRaises(ValueError):
                    m2v_conv2d.emit(**bad)

    def test_header_and_extension(self):
        blob = m2v_conv2d.emit()
        self.assertEqual(blob[:4], b"\x03\x02#\x07")
        self.assertIn(b"SPV_KHR_cooperative_matrix", blob)


    def test_every_combo_computes_the_reference(self):
        for combo in COMBOS:
            with self.subTest(**combo):
                cin, cout = combo["cin"], combo["cout"]
                act, w, d = harness.values(16 * cin, 1), harness.values(cin * cout, 2), harness.values(16 * cout, 3)
                want = harness.expected(act, w, d, None, None, 16, cout, cin, acc=combo["accumulate"])
                harness.execute(m2v_conv2d.emit(**combo), [act, w, d])
                self.assertEqual(d, want)


COMBOS = [{"cin": cin, "cout": cout, "accumulate": acc}
          for cin in (16, 32) for cout in (16, 32) for acc in (True, False)]


class ValidSpirv(unittest.TestCase):
    def test_every_combo_validates_and_disassembles(self):
        val = tool("SPIRV_VAL", "spirv-val")
        dis = tool("SPIRV_DIS", "spirv-dis")
        asm = tool("SPIRV_AS", "spirv-as")
        with tempfile.TemporaryDirectory() as td:
            probe = pathlib.Path(td) / "probe.spv"
            probe.write_bytes(m2v_conv2d.emit())
            r = subprocess.run([val, "--target-env", "vulkan1.3", str(probe)],
                               capture_output=True, text=True, check=False)
            if r.returncode != 0 and "6022" in (r.stdout + r.stderr):
                self.skipTest(f"{val} does not know CooperativeMatrixKHR (capability 6022)")
            for combo in COMBOS:
                with self.subTest(**combo):
                    path = pathlib.Path(td) / "c.spv"
                    path.write_bytes(m2v_conv2d.emit(**combo))
                    r = subprocess.run([val, "--target-env", "vulkan1.3", str(path)],
                                       capture_output=True, text=True, check=False)
                    self.assertEqual(r.returncode, 0, f"{combo}: {r.stdout}{r.stderr}")
                    d = subprocess.run([dis, str(path)], capture_output=True, text=True, check=False)
                    self.assertEqual(d.returncode, 0, d.stderr)
                    text = d.stdout
                    k_bands = (combo.get("cin") or 16) // 16
                    n_bands = (combo.get("cout") or 16) // 16
                    self.assertEqual(text.count("OpCooperativeMatrixMulAddKHR"), k_bands * n_bands)
                    self.assertIn("OpTypeCooperativeMatrixKHR", text)
                    self.assertIn("OpCooperativeMatrixLoadKHR", text)
                    self.assertIn("OpCooperativeMatrixStoreKHR", text)
                    self.assertIn("CooperativeMatrixKHR", text)
                    self.assertIn("SPV_KHR_cooperative_matrix", text)
                    if combo.get("accumulate", True):
                        self.assertIn("OpCooperativeMatrixLoadKHR", text)
                    else:
                        self.assertIn("OpConstantNull", text)
                    rt = pathlib.Path(td) / "rt.spv"
                    a = subprocess.run([asm, "-o", str(rt), "-"], input=text,
                                       capture_output=True, text=True, check=False)
                    self.assertEqual(a.returncode, 0, a.stderr)
                    v = subprocess.run([val, "--target-env", "vulkan1.3", str(rt)],
                                       capture_output=True, text=True, check=False)
                    self.assertEqual(v.returncode, 0, v.stderr)


# Strides, channel counts and mode all arrive at run time, as they do in a real kernel.
KERNEL = """
kernel void {name}(device float* a, device float* w, device float* d, int cin, int cout, int la, int lw, int ld, int acc) {{
  typedef dextents<int, 2> E;
  typedef tensor<device float, E, tensor_inline> T;
  T ta(a, E(cin, 16), E(1, la)), tw(w, E(cout, cin), E(1, lw)), td(d, E(cout, 16), E(1, ld));
  convolution2d_descriptor desc(1, 1, 1, 1, 1, 1, 1, false,
      acc ? convolution2d_descriptor::mode::multiply_accumulate : convolution2d_descriptor::mode::multiply);
  convolution2d<{scope}> op(desc);
  op.run(ta, tw, td);
}}
"""

DRIVER = r"""
#include <cmath>
#include <cstdio>
#include <cstdlib>
typedef unsigned uint;
static uint lane, group;
static int tiles;
uint get_sub_group_local_id() { return lane; }
uint get_sub_group_id() { return group; }
float fma(float a, float b, float c) { return std::fma((double)a, (double)b, (double)c); }
float exp(float x) { return std::exp((double)x); }
float fabs(float x) { return x < 0 ? -x : x; }
float fmax(float a, float b) { return a > b ? a : b; }
float max(float a, float b) { return a > b ? a : b; }
extern "C" {
void m2v_conv2d_f32(const float* a, uint la, const float* w, uint lw, float* d, uint ld, uint flags) {
  tiles++;
  for (int r = 0; r < 16; r++) for (int c = 0; c < 16; c++) {
    float s = flags & 1 ? d[r * ld + c] : 0;
    for (int k = 0; k < 16; k++) s += a[r * la + k] * w[k * lw + c];
    d[r * ld + c] = s;
  }
}
void conv(float*, float*, float*, int, int, int, int, int, int);
void conv_x2(float*, float*, float*, int, int, int, int, int, int);
}
int main(int, char** v) {
  static float a[1 << 16], w[1 << 16], d[1 << 16];
  float* in[3] = {a, w, d};
  const int n[3] = {atoi(v[1]), atoi(v[2]), atoi(v[3])};
  int p[6];
  for (int i = 0; i < 3; i++) if (fread(in[i], 4, n[i], stdin) != (size_t)n[i]) return 2;
  for (int i = 0; i < 6; i++) p[i] = atoi(v[6 + i]);
  const int groups = atoi(v[4]), lanes = atoi(v[5]);
  for (group = 0; group < (uint)groups; group++)
    for (lane = 0; lane < (uint)lanes; lane++)
      (groups > 1 ? conv_x2 : conv)(a, w, d, p[0], p[1], p[2], p[3], p[4], p[5]);
  printf("%d\n", tiles);
  for (int i = 0; i < n[2]; i++) printf("%.9g\n", d[i]);
}
"""

# (Cin, Cout, activation / weight / destination row strides)
TILES = [(16, 16, 16, 16, 16), (32, 16, 32, 16, 16), (16, 32, 16, 32, 32), (32, 32, 32, 32, 32),
         (16, 32, 48, 40, 64), (32, 16, 64, 32, 24)]  # the last two are padded: a row stride is not a channel count
SCALAR = [(8, 24, 8, 24, 24), (48, 20, 48, 20, 20), (64, 16, 64, 16, 16), (3, 5, 8, 8, 8)]


def view(rows, cols, stride, seed, pad):
    """rows x cols values at the given row stride; pad fills the gaps and 64 rows past the end."""
    v, out = iter(harness.values(rows * cols, seed)), []
    for _ in range(rows):
        out += [next(v) for _ in range(cols)] + [pad] * (stride - cols)
    return out + [pad] * (64 * stride)


class Shim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.exe = harness.build_shim(pathlib.Path(cls.dir.name), KERNEL.format(name="conv", scope="execution_simdgroup")
                                     + KERNEL.format(name="conv_x2", scope="execution_simdgroups<2>"), DRIVER)

    def check(self, path, shape, acc, groups, lanes, tiles):
        cin, cout, la, lw, ld = shape
        with self.subTest(path=path, cin=cin, cout=cout, strides=(la, lw, ld), acc=acc, groups=groups):
            # NaN outside every operand poisons the result of any read that leaves it
            a, w = view(16, cin, la, 1, math.nan), view(cin, cout, lw, 2, math.nan)
            d = view(16, cout, ld, 3, 777.0)
            want = list(d)
            for r, c in itertools.product(range(16), range(cout)):
                want[r * ld + c] = (d[r * ld + c] if acc else 0.0) + sum(a[r * la + k] * w[k * lw + c] for k in range(cin))
            r = subprocess.run([str(self.exe[path]), *(str(x) for x in (len(a), len(w), len(d), groups, lanes, *shape, acc))],
                               input=b"".join(struct.pack(f"<{len(x)}f", *x) for x in (a, w, d)),
                               capture_output=True, timeout=60, check=False)
            self.assertEqual(r.returncode, 0, r.stderr)
            got_tiles, *got = r.stdout.split()
            self.assertEqual(int(got_tiles), tiles)
            wrong = [(i // ld, i % ld, float(x), y) for i, (x, y) in enumerate(zip(got, want)) if float(x) != y]
            self.assertEqual(wrong[:3], [], f"{len(wrong)} wrong elements (row, column, got, want)")

    def test_cooperative_matrix_path_matches_the_reference(self):
        for shape, acc in itertools.product(TILES, (0, 1)):
            self.check("coopmat", shape, acc, 1, 1, shape[0] // 16 * (shape[1] // 16))

    def test_scalar_path_matches_the_reference(self):
        for shape, acc in itertools.product(TILES + SCALAR, (0, 1)):
            self.check("emulated", shape, acc, 1, 32, 0)
        for shape, acc in itertools.product(SCALAR, (0, 1)):  # shapes the tile path must decline
            self.check("coopmat", shape, acc, 1, 32, 0)

    def test_two_simdgroups_accumulate_once(self):
        for path, shape in itertools.product(("coopmat", "emulated"), ((16, 32, 16, 32, 32), (32, 16, 32, 16, 16))):
            self.check(path, shape, 1, 2, 32, 0)


class EndToEnd(unittest.TestCase):
    def test_patched_clspv_compiles_every_kernel_to_cooperative_matrices(self):
        with tempfile.TemporaryDirectory() as td:
            text = harness.compile_case(td, "coopmat_conv2d")
        bodies = text.split(" = OpFunction ")[1:]
        self.assertEqual(text.count("OpEntryPoint"), 3)
        self.assertEqual(sum("OpCooperativeMatrixMulAddKHR" in b for b in bodies), 3)
        self.assertIn("OpMemoryModel Logical Vulkan", text)
        self.assertNotIn(" Coherent", text)
        # literal shapes: one MulAdd per 16-channel input block and 16-channel output block, no more
        for name, muladds in (("conv_32_to_16", 2), ("conv_16_to_32_tg", 2)):
            fn = re.search(rf'OpEntryPoint GLCompute (%\S+) "{name}"', text).group(1)
            body = text.split(f"{fn} = OpFunction ")[1].split("OpFunctionEnd")[0]
            self.assertEqual(body.count("OpCooperativeMatrixMulAddKHR"), muladds, name)


if __name__ == "__main__":
    unittest.main()
