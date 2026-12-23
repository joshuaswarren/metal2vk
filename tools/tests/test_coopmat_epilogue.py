#!/usr/bin/env python3
"""matmul2d + bias/activation epilogue checks, three layers:

  Emitted   every m2v_coopmat.py module with an epilogue is spirv-val clean (vulkan1.3) and computes the right numbers when
            a small interpreter executes it. The interpreter numbers a matrix's components in a scrambled order, because
            the extension leaves that order to the implementation: a bias added per component would fail here.
  Shim      MetalPerformancePrimitives.h compiled for this machine and run. The cooperative-matrix path (the m2v_cm16_*
            builtins are defined by the driver below) and the per-lane emulation are both compared with a reference.
  EndToEnd  clang -> patched clspv -> spirv-val on kernels that take the path. Needs CLANG, OPT and CLSPV.

None of this is a GPU run. Tool paths: SPIRV_VAL / SPIRV_DIS / CLANG / OPT / CLSPV, else PATH; a missing tool skips its
layer, or fails it when M2V_REQUIRE_E2E is set.
"""
import itertools
import math
import os
import pathlib
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
import m2v_coopmat as mc  # noqa: E402

ACT = {
    None: lambda x: x,
    "relu": lambda x: max(x, 0.0),
    "silu": lambda x: x / (1 + math.exp(-x)),
    "sigmoid": lambda x: 1 / (1 + math.exp(-x)),
}


def tool(env, name):
    p = shutil.which(os.environ.get(env) or name)
    if not p:
        if os.environ.get("M2V_REQUIRE_E2E"):
            raise AssertionError(f"{name} not found and M2V_REQUIRE_E2E is set (set {env})")
        raise unittest.SkipTest(f"{name} not found (set {env} or add it to PATH)")
    return p


def values(n, seed):
    r = random.Random(seed)
    return [r.randint(-8, 8) / 4 for _ in range(n)]


def expected(a, b, d, bias, act, m, n, k, ta=False, tb=False, acc=False):
    """Row-major D from packed A and B; ta/tb say the operand is stored transposed."""
    out = []
    for r, c in itertools.product(range(m), range(n)):
        x = d[r * n + c] if acc else 0.0
        for i in range(k):
            x += a[i * m + r if ta else r * k + i] * b[c * k + i if tb else i * n + c]
        out.append(ACT[act](x + (bias[c] if bias else 0.0)))
    return out


def execute(blob, buffers):
    """Run an m2v_coopmat module on lists of floats (index = binding). One invocation holds all 256 components."""
    words = struct.unpack(f"<{len(blob) // 4}I", blob)
    order = list(range(256))
    random.Random(7).shuffle(order)
    code, labels, val, binding = [], {}, {}, {}
    i = 5
    while i < len(words):
        n, op = words[i] >> 16, words[i] & 0xFFFF
        code.append((op, words[i + 1:i + n]))
        if op == mc.OpLabel:
            labels[words[i + 1]] = len(code)
        i += n
    f32 = next(o[0] for op, o in code if op == mc.OpTypeFloat)
    matrix = {o[0] for op, o in code if op == mc.OpTypeCooperativeMatrixKHR}
    pc, block, came_from = 0, None, None
    while True:
        op, o = code[pc]
        pc += 1
        if op == mc.OpDecorate and o[1] == 33:
            binding[o[0]] = o[2]
        elif op == mc.OpConstant:
            val[o[1]] = struct.unpack("<f", struct.pack("<I", o[2]))[0] if o[0] == f32 else o[2]
        elif op == mc.OpConstantNull:
            val[o[1]] = [0.0] * 256
        elif op == mc.OpVariable:
            val[o[1]] = buffers[binding[o[1]]] if o[1] in binding else [None] * 256
        elif op == mc.OpAccessChain:
            index = val[o[-1]]
            val[o[1]] = (val[o[2]], index if o[2] in binding else order[index])
        elif op == mc.OpLoad:
            src = val[o[2]]
            val[o[1]] = list(src) if o[0] in matrix else src[0][src[1]]
        elif op == mc.OpStore:
            dst, v = val[o[0]], val[o[1]]
            if isinstance(v, list):
                dst[:] = v
            else:
                dst[0][dst[1]] = v
        elif op == mc.OpCooperativeMatrixLoadKHR:
            (mem, at), col, stride = val[o[2]], val[o[3]], val[o[4]]
            val[o[1]] = [mem[at + (c * stride + r if col else r * stride + c)]
                         for r in range(16) for c in range(16)]
        elif op == mc.OpCooperativeMatrixStoreKHR:
            (mem, at), v, stride = val[o[0]], val[o[1]], val[o[3]]
            for r, c in itertools.product(range(16), range(16)):
                mem[at + r * stride + c] = v[r * 16 + c]
        elif op == mc.OpCooperativeMatrixMulAddKHR:
            a, b, c = (val[x] for x in o[2:5])
            val[o[1]] = [c[r * 16 + j] + sum(a[r * 16 + k] * b[k * 16 + j] for k in range(16))
                         for r in range(16) for j in range(16)]
        elif op == mc.OpCooperativeMatrixLengthKHR:
            val[o[1]] = 256
        elif op in (mc.OpFAdd, mc.OpIAdd):
            x, y = val[o[2]], val[o[3]]
            val[o[1]] = [p + q for p, q in zip(x, y)] if isinstance(x, list) else x + y
        elif op == mc.OpFMul:
            val[o[1]] = val[o[2]] * val[o[3]]
        elif op == mc.OpFDiv:
            val[o[1]] = val[o[2]] / val[o[3]]
        elif op == mc.OpFNegate:
            val[o[1]] = -val[o[2]]
        elif op in (mc.OpULessThan, mc.OpFOrdLessThan):
            val[o[1]] = val[o[2]] < val[o[3]]
        elif op == mc.OpSelect:
            val[o[1]] = val[o[3]] if val[o[2]] else val[o[4]]
        elif op == mc.OpExtInst:
            args = [val[x] for x in o[4:]]
            val[o[1]] = {mc.GLSL_FABS: abs, mc.GLSL_EXP: math.exp, mc.GLSL_FMAX: max}[o[3]](*args)
        elif op == mc.OpLabel:
            block = o[0]
        elif op == mc.OpPhi:
            val[o[1]] = next(val[v] for v, parent in zip(o[2::2], o[3::2]) if parent == came_from)
        elif op in (mc.OpBranch, mc.OpBranchConditional):
            target = o[0] if op == mc.OpBranch else o[1] if val[o[0]] else o[2]
            came_from, pc = block, labels[target] - 1
        elif op == mc.OpReturn:
            return


EPILOGUES = [(b, a) for b in (False, True) for a in ACT if b or a]
SHAPES = [dict(n=n, transpose_a=ta, transpose_b=tb, accumulate=acc)
          for n in (16, 32) for ta in (False, True) for tb in (False, True) for acc in (False, True)]


class Emitted(unittest.TestCase):
    def test_no_epilogue_leaves_the_module_unchanged(self):
        for shape in SHAPES:
            self.assertEqual(mc.emit(**shape), mc.emit(**shape, bias=False, activation=None))
            self.assertNotIn(b"GLSL.std.450", mc.emit(**shape))

    def test_unknown_activation_is_refused(self):
        with self.assertRaises(ValueError):
            mc.emit(activation="tanh")

    def test_every_epilogue_validates(self):
        val = tool("SPIRV_VAL", "spirv-val")
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "m.spv"
            for shape, (bias, act) in itertools.product(SHAPES, EPILOGUES):
                with self.subTest(**shape, bias=bias, act=act):
                    path.write_bytes(mc.emit(**shape, bias=bias, activation=act))
                    r = subprocess.run([val, "--target-env", "vulkan1.3", str(path)], capture_output=True, text=True)
                    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_every_epilogue_computes_the_reference(self):
        for shape, (bias, act) in itertools.product(SHAPES, [(False, None)] + EPILOGUES):
            with self.subTest(**shape, bias=bias, act=act):
                n = shape["n"]
                a, b, d, bv = values(256, 1), values(16 * n, 2), values(16 * n, 3), values(n, 4)
                want = expected(a, b, d, bv if bias else None, act, 16, n, 16, shape["transpose_a"],
                                shape["transpose_b"], shape["accumulate"])
                execute(mc.emit(**shape, bias=bias, activation=act), [a, b, d, bv])
                self.assertLess(max(abs(x - y) for x, y in zip(d, want)), 1e-9)


# (name, M, N, K, transposeA, transposeB, accumulate, bias, activation, simdgroups); run_* call matmul2d::run
KERNELS = [
    ("plain", 16, 16, 16, 0, 0, 0, 0, None, 1),
    ("add_bias", 16, 32, 16, 0, 0, 0, 1, None, 1),
    ("linear_silu", 16, 32, 64, 0, 1, 0, 1, "silu", 1),       # nn.Linear weights: B stored [N, K]
    ("acc_relu", 32, 16, 32, 1, 0, 1, 0, "relu", 1),
    ("acc_bias_sigmoid", 16, 16, 32, 1, 1, 1, 1, "sigmoid", 1),
    ("rows4_silu", 64, 64, 32, 0, 1, 0, 1, "silu", 4),        # the Qwen4 bf16_nax tile: 64x64, one 16-row slab per simdgroup
    ("bands2_relu", 16, 64, 16, 0, 1, 0, 1, "relu", 2),       # one 16-row tile: a column band per simdgroup
    ("run_acc_tb", 16, 32, 16, 0, 1, 1, 0, None, 1),
    ("run_ta", 16, 16, 16, 1, 0, 0, 0, None, 1),
]

KERNEL = """
kernel void {name}(device float* a, device float* b, device float* d, device float* bias) {{
  typedef tensor<device float, dextents<int, 2>, tensor_inline> T;
  T ta(a, dextents<int, 2>({ax}, {ay})), tb(b, dextents<int, 2>({bx}, {by})), td(d, dextents<int, 2>({n}, {m}));
  constexpr auto desc = matmul2d_descriptor({m}, {n}, {k}, {ta}, {tb}, false, matmul2d_descriptor::mode::{mode});
  matmul2d<desc, {scope}> op;
  op.{call};
}}
"""


# clang predeclares the shuffle for SPIR targets only; the header names it for cooperative sources, unused here
SHIM_HEAD = """float sub_group_shuffle(float, uint);
#include "metal_stdlib"
#include "MetalPerformancePrimitives/MetalPerformancePrimitives.h"
using namespace metal;
using namespace mpp::tensor_ops;
"""


def kernel_source():
    src = []
    for name, m, n, k, ta, tb, acc, bias, act, sg in KERNELS:
        src.append(KERNEL.format(
            name=name, m=m, n=n, k=k, ta="true" if ta else "false", tb="true" if tb else "false",
            ax=m if ta else k, ay=k if ta else m, bx=k if tb else n, by=n if tb else k,
            mode="multiply_accumulate" if acc else "multiply",
            scope="execution_simdgroup" if sg == 1 else f"execution_simdgroups<{sg}>",
            call="run(ta, tb, td)" if name.startswith("run_") else "m2v_run_epilogue(ta, tb, td, %s, m2v_epilogue::%s{})" % (
                "(const device float*)bias" if bias else "m2v_epilogue::no_bias{}", act or "identity")))
    return "\n".join(src) + "\n"


# Host definitions of what the kernels call. The tile builtins act for a whole subgroup, so one call per simdgroup runs
# them; the emulated path runs once per lane.
DRIVER = r"""
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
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
static float T[16][16];
// Which invocation accesses an element is implementation-dependent, so reading a tile back after storing it is a race.
static std::set<const float*> stored;
#define EACH for (int r = 0; r < 16; r++) for (int c = 0; c < 16; c++)
extern "C" {
void m2v_cm16_zero() { std::memset(T, 0, sizeof T); }
void m2v_cm16_load(const float* p, uint s) {
  if (stored.count(p)) { std::fputs("a tile was loaded after it was stored\n", stderr); std::exit(3); }
  EACH T[r][c] = p[r * s + c];
}
void m2v_cm16_mma(const float* a, uint la, const float* b, uint lb, uint fl) {
  EACH for (int k = 0; k < 16; k++)
    T[r][c] += (fl & 1 ? a[k * la + r] : a[r * la + k]) * (fl & 2 ? b[c * lb + k] : b[k * lb + c]);
}
void m2v_cm16_bias(const float* p) { EACH T[r][c] += p[c]; }
uint m2v_cm16_length() { return 256; }
float m2v_cm16_get(uint i) { return T[i / 16][i % 16]; }
void m2v_cm16_set(uint i, float v) { T[i / 16][i % 16] = v; }
void m2v_cm16_store(float* p, uint s) { tiles++; stored.insert(p); EACH p[r * s + c] = T[r][c]; }
void m2v_matmul2d_f32(const float* a, uint la, const float* b, uint lb, float* d, uint ld, uint fl) {
  if (fl & 4) m2v_cm16_load(d, ld); else m2v_cm16_zero();
  m2v_cm16_mma(a, la, b, lb, fl);
  m2v_cm16_store(d, ld);
}
@DECLS@
}
int main(int argc, char** argv) {
  static float a[1 << 16], b[1 << 16], d[1 << 16], bias[1 << 12];
  const int n[4] = {atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5])};
  float* in[4] = {a, b, d, bias};
  for (int i = 0; i < 4; i++) if (fread(in[i], 4, n[i], stdin) != (size_t)n[i]) return 2;
  const int lanes = atoi(argv[7]);
  for (group = 0; group < (uint)atoi(argv[6]); group++)
    for (lane = 0; lane < (uint)lanes; lane++) {
@CALLS@
    }
  printf("%d\n", tiles);
  for (int i = 0; i < n[2]; i++) printf("%.9g\n", d[i]);
}
"""


def build_shim(td, kernels, driver, coopmat="-DM2V_MPP_COOPMAT"):
    """Compile kernels (SHIM_HEAD + kernel source) with and without the coopmat define; {path: executable}."""
    clang, cxx = tool("CLANG", "clang"), tool("CXX", "c++")
    (td / "k.cl").write_text(SHIM_HEAD + kernels)
    (td / "driver.cpp").write_text(driver)
    flags = ["--target=x86_64-unknown-linux-gnu", "-x", "cl", "-cl-std=clc++2021", "-Xclang", "-finclude-default-header",
             "-cl-ext=-__opencl_c_generic_address_space", "-O1", "-fPIC", "-w", f"-I{ROOT / 'include'}"]
    # a clang too old for the shim says nothing about these kernels
    (td / "probe.cl").write_text(SHIM_HEAD)
    r = subprocess.run([clang, *flags, "-fsyntax-only", str(td / "probe.cl")], capture_output=True, text=True, timeout=300)
    if r.returncode and not os.environ.get("M2V_REQUIRE_E2E"):
        raise unittest.SkipTest(f"{clang} cannot parse the shim:\n{r.stderr[-1000:]}")
    built = {}
    for path, defs in (("coopmat", [coopmat]), ("emulated", [])):
        obj, exe = td / f"{path}.o", td / path
        r = subprocess.run([clang, *flags, *defs, "-c", str(td / "k.cl"), "-o", str(obj)],
                           capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise AssertionError(f"the shim does not compile ({path}):\n{r.stderr[-3000:]}")
        r = subprocess.run([cxx, "-O1", "-w", "-pthread", str(td / "driver.cpp"), str(obj), "-o", str(exe)],
                           capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise AssertionError(f"the driver does not link ({path}):\n{r.stderr[-3000:]}")
        built[path] = exe
    return built


def compile_case(td, case, defs="-DM2V_MPP_COOPMAT"):
    """clang -> patched clspv -> spirv-val on cases/<case>.cl with the cooperative-matrix path on; the disassembly."""
    clang, opt, clspv = tool("CLANG", "clang"), tool("OPT", "opt"), tool("CLSPV", "clspv")
    val, dis = tool("SPIRV_VAL", "spirv-val"), tool("SPIRV_DIS", "spirv-dis")
    env = dict(os.environ, CLANG=clang, OPT=opt, CLSPV=clspv, M2V_DEFS=defs,
               UZU_ROOT=os.environ.get("UZU_ROOT", td),  # compile.sh insists on it; these cases do not use uzu
               PATH=os.pathsep.join([str(pathlib.Path(val).parent), os.environ["PATH"]]))
    log = subprocess.run(["bash", str(ROOT / "compile.sh"), td, case], env=env, capture_output=True, text=True, timeout=600)
    spv = pathlib.Path(td) / f"{case}.spv"
    if not (spv.exists() and spv.stat().st_size):
        raise AssertionError(f"no SPIR-V for {case}:\n{log.stdout}{log.stderr}")
    r = subprocess.run([val, "--target-env", "vulkan1.3", str(spv)], capture_output=True, text=True)
    if r.returncode:
        raise AssertionError(f"spirv-val rejects {case}:\n{r.stdout}{r.stderr}")
    return subprocess.run([dis, "--no-color", str(spv)], capture_output=True, text=True, check=True).stdout


class Shim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        names = [k[0] for k in KERNELS]
        cls.exe = build_shim(pathlib.Path(cls.dir.name), kernel_source(), DRIVER.replace(
            "@DECLS@", "\n".join(f"void {n}(float*, float*, float*, float*);" for n in names)).replace(
            "@CALLS@", "\n".join(f'      if (!strcmp(argv[1], "{n}")) {n}(a, b, d, bias);' for n in names)))

    def check(self, path, lanes):
        for name, m, n, k, ta, tb, acc, bias, act, sg in KERNELS:
            with self.subTest(path=path, kernel=name):
                a, b, d, bv = values(m * k, 5), values(k * n, 6), values(m * n, 7), values(n, 8)
                raw = b"".join(struct.pack(f"<{len(x)}f", *x) for x in (a, b, d, bv))
                r = subprocess.run([str(self.exe[path]), name, *(str(len(x)) for x in (a, b, d, bv)), str(sg), str(lanes)],
                                   input=raw, capture_output=True, timeout=60)
                self.assertEqual(r.returncode, 0, r.stderr)
                tiles, *got = r.stdout.split()
                self.assertEqual(int(tiles), m * n // 256 if path == "coopmat" else 0)
                want = expected(a, b, d, bv if bias else None, act, m, n, k, ta, tb, acc)
                self.assertLess(max(abs(float(x) - y) for x, y in zip(got, want)), 1e-4)

    def test_cooperative_matrix_path_matches_the_reference(self):
        self.check("coopmat", 1)

    def test_emulated_path_matches_the_reference(self):
        self.check("emulated", 32)


class EndToEnd(unittest.TestCase):
    def test_patched_clspv_emits_the_epilogue(self):
        with tempfile.TemporaryDirectory() as td:
            text = compile_case(td, "coopmat_epilogue")
        for op in ("TypeCooperativeMatrixKHR", "CooperativeMatrixLoadKHR", "CooperativeMatrixMulAddKHR",
                   "CooperativeMatrixLengthKHR", "CooperativeMatrixStoreKHR"):
            self.assertIn("Op" + op, text)
        kernels = text.count("OpEntryPoint")
        self.assertEqual(kernels, 4)
        bodies = text.split(" = OpFunction ")[1:]  # none of the kernels fell back to the emulation
        self.assertEqual(sum("OpCooperativeMatrixMulAddKHR" in b for b in bodies), kernels)
        self.assertIn("OpMemoryModel Logical Vulkan", text)
        self.assertNotIn(" Coherent", text)
        accumulator = next(line.split()[0] for line in text.splitlines()
                           if "OpTypeCooperativeMatrixKHR" in line and line.split()[-1] == "%uint_2")
        self.assertRegex(text, rf"OpFAdd {accumulator} ")  # the bias is added to the whole matrix


if __name__ == "__main__":
    unittest.main()
