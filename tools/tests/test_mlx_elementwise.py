#!/usr/bin/env python3
"""MLX's elementwise kernels (binary, binary_two, unary, ternary, copy), checked in three layers:

  Rewrites  the source rewrites of sweep/m2v_sweep.py that these kernels need, on text. Needs no tools.
  Shim      small kernels, no MLX needed: a literal without a suffix is a float, abs clears the sign of -0.0, and a NaN is still a
            NaN after narrowing to bfloat, whatever its payload.
  Kernels   MLX's own kernels, from the checkout named by MLX_SRC, through the whole pipeline to a module that spirv-val accepts.
            The LLVM IR that clspv compiled into that module then runs on this machine, and every output must equal a NumPy
            reference in every bit (any NaN equals any NaN).

Layers 2 and 3 need CLANG, OPT, CLSPV, SPIRV_VAL and a C++ compiler on x86-64. The numbers check the front end, the shim and the IR
passes, not clspv's own translation and not a GPU: Vulkan lets a device round a division differently, for example. A missing tool
skips a layer, or fails it when M2V_REQUIRE_E2E is set.
"""
import concurrent.futures as cf
import ctypes
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:
    np = None

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(HERE), str(ROOT / "sweep"), str(ROOT / "sweep/mlx-core")]
import m2v_sweep  # noqa: E402
import mlx_core_run  # noqa: E402
import test_coopmat_epilogue as harness  # noqa: E402

# What the IR calls. The names are the mangled OpenCL builtins; the loop stands for the dispatch.
RUNTIME = r"""
#include <cmath>
static unsigned pos[3], grid[3];
#define AS(sym) __asm__(sym)
unsigned m2v_gid(unsigned d) AS("_Z13get_global_idj");
unsigned m2v_gid(unsigned d) { return d < 3 ? pos[d] : 0; }
unsigned m2v_gsz(unsigned d) AS("_Z15get_global_sizej");
unsigned m2v_gsz(unsigned d) { return d < 3 ? grid[d] : 1; }
#define F1(f, n) float m2v_##f(float) AS("_Z" #n #f "f"); float m2v_##f(float x) { return std::f(x); } \
  _Float16 m2v_##f(_Float16) AS("_Z" #n #f "Dh"); _Float16 m2v_##f(_Float16 x) { return (_Float16)std::f((float)x); }
#define F2(f, n) float m2v_##f(float, float) AS("_Z" #n #f "ff"); float m2v_##f(float x, float y) { return std::f(x, y); } \
  _Float16 m2v_##f(_Float16, _Float16) AS("_Z" #n #f "DhDh"); \
  _Float16 m2v_##f(_Float16 x, _Float16 y) { return (_Float16)std::f((float)x, (float)y); }
#define P1(f, n) int m2v_##f(float) AS("_Z" #n #f "f"); int m2v_##f(float x) { return std::f(x); } \
  int m2v_##f(_Float16) AS("_Z" #n #f "Dh"); int m2v_##f(_Float16 x) { return std::f((float)x); }
F1(fabs, 4) F1(floor, 5) F1(ceil, 4) F1(rint, 4) F1(trunc, 5) F1(sqrt, 4) F1(log, 3) F1(exp, 3) F1(sin, 3) F1(cos, 3)
F2(fmod, 4) F2(pow, 3) F2(atan2, 5) F2(copysign, 8)
P1(isnan, 5) P1(isinf, 5) P1(isfinite, 8)
typedef float m2v_f4 __attribute__((vector_size(16)));
m2v_f4 m2v_fabs(m2v_f4) AS("_Z4fabsDv4_f");
m2v_f4 m2v_fabs(m2v_f4 x) { return m2v_f4{std::fabs(x[0]), std::fabs(x[1]), std::fabs(x[2]), std::fabs(x[3])}; }
float m2v_ldexp(float, int) AS("_Z5ldexpfi");
float m2v_ldexp(float x, int e) { return std::ldexp(x, e); }
float m2v_fma(float, float, float) AS("_Z3fmafff");
float m2v_fma(float x, float y, float z) { return std::fma(x, y, z); }
extern "C" void @NAME@(@PARAMS@);
extern "C" void run(unsigned nx, unsigned ny, unsigned nz, void** a) {
  grid[0] = nx; grid[1] = ny; grid[2] = nz;
  for (pos[2] = 0; pos[2] < nz; pos[2]++)
    for (pos[1] = 0; pos[1] < ny; pos[1]++)
      for (pos[0] = 0; pos[0] < nx; pos[0]++) @NAME@(@ARGS@);
}
"""


class Kernel:
    """One kernel of a .metal file: a valid module, and the IR clspv made it from as a library for this machine."""
    runtime = RUNTIME

    def __init__(self, msl, name, td):
        row, paths = m2v_sweep.compile_entry(msl, name=name, outdir=td, include_dirs=[])
        if row["val"] != "ok":
            raise AssertionError(f"{name}: no valid SPIR-V: {row['error']}")
        self.args = [a["name"] for a in row["args"] if a["kind"] != "builtin"]
        self.paths = paths
        ir = re.sub(r"(?m)^target (datalayout|triple) = .*$", "", paths["ll"].read_text())
        ir = re.sub(r"\bspir_(kernel|func) ", "", ir)
        if re.search(r"\bdouble\b", ir):
            raise AssertionError(f"{name}: the kernel computes in double, which Metal does not have")
        base = pathlib.Path(td) / f"host_{name}"
        base.with_suffix(".ll").write_text(ir)
        n = len(self.args)
        base.with_suffix(".cpp").write_text(self.runtime.replace("@NAME@", name).replace("@PARAMS@", ", ".join(["void*"] * n)).replace(
            "@ARGS@", ", ".join(f"a[{i}]" for i in range(n))))
        obj, lib = base.with_suffix(".o"), base.with_suffix(".so")
        for cmd in ([m2v_sweep.CLANG, "--target=x86_64-unknown-linux-gnu", "-mf16c", "-O1", "-ffp-contract=off", "-fPIC", "-w", "-x", "ir", "-c",
                     str(base.with_suffix(".ll")), "-o", str(obj)],
                    [harness.tool("CXX", "c++"), "-O1", "-mf16c", "-ffp-contract=off", "-fPIC", "-shared", str(base.with_suffix(".cpp")), str(obj),
                     "-Wl,--no-undefined", "-lm", "-o", str(lib)]):
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
            if r.returncode:
                raise AssertionError(f"{name}: {' '.join(cmd[:3])}: {r.stderr[-1500:]}")
        self.lib = ctypes.CDLL(str(lib))

    def __call__(self, grid, **buffers):
        if sorted(buffers) != sorted(self.args):
            raise AssertionError(f"the kernel's arguments are {self.args}, not {sorted(buffers)}")
        ptrs = (ctypes.c_void_p * len(self.args))(*[buffers[a].ctypes.data for a in self.args])
        self.lib.run(*[ctypes.c_uint(g) for g in (*grid, 1, 1)[:3]], ptrs)


# ---- values. bfloat arrays hold the 16 raw bits (np.uint16) and the type tag "bfloat16" ----
DTYPES = {"bool_": "u1", "uint8": "u1", "int8": "i1", "uint32": "u4", "int32": "i4", "int64": "i8", "float16": "f2", "float32": "f4",
          "bfloat16": "u2"}


def widen(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def narrow(x):
    """float32 to the nearest bfloat, ties to even. By arithmetic in float64, not by the bit formula of the code under test: a
    bfloat has 8 significant bits and float32's exponents, so its values near x are the multiples of 2^(e - 7), 2^e <= |x|."""
    x = np.ascontiguousarray(x, np.float32)
    fin = np.where(np.isfinite(x), x, 0).astype(np.float64)
    step = np.ldexp(1.0, np.maximum(np.frexp(fin)[1] - 1, -126) - 7)
    with np.errstate(over="ignore", invalid="ignore"):
        near = np.copysign(np.rint(fin / step) * step, x).astype(np.float32)  # past the largest bfloat this is infinity
    bits = np.where(np.isfinite(x), near, x).astype(np.float32).view(np.uint32)
    if (bits[np.isfinite(x)] & 0xFFFF).any():
        raise AssertionError("the reference is not a bfloat")
    return np.where(np.isnan(x), 0x7FC0, bits >> 16).astype(np.uint16)


def values(t, seed, n=6000):
    """Every bit pattern for the 16-bit floats; edge cases and random bits for the other types."""
    rng = np.random.default_rng(seed)
    if t == "bool_":
        return rng.integers(0, 2, n, np.uint8)
    if t in ("float16", "bfloat16"):
        return rng.permutation(np.arange(65536, dtype=np.uint16)).view(DTYPES[t])
    dt = np.dtype(DTYPES[t])
    x = np.frombuffer(rng.bytes(n * dt.itemsize), dt).copy()
    if t == "float32":
        x[::3] = (rng.standard_normal(len(x[::3])) * 100).astype(np.float32)
        edge = [0.0, -0.0, 1, -1, np.inf, -np.inf, np.nan, 1e-45, -1e-45, 3.4028235e38, 0.5, 1.5, 2.5, -2.5, 1 + 2.0**-8, 1 + 3 * 2.0**-8]
    else:
        info = np.iinfo(dt)
        edge = [0, 1, 2, 3, 7, info.max, info.min, info.max - 1, info.max // 2]
    x[:len(edge)] = np.array(edge, dt)
    if t == "float32":  # NaNs whose payload the rounding to bfloat could carry into the sign, or round away
        x.view(np.uint32)[len(edge):len(edge) + 6] = [0x7FFFFFFF, 0xFFFFFFFF, 0x7FFF8000, 0x7F800001, 0xFF800001, 0x7F807FFF]
    return x.view(f"u{dt.itemsize}")[rng.permutation(len(x))].view(dt)


def fp(f):
    """A float operation on a type tag: bfloat computes in float and narrows, as Metal does."""
    def g(t, *xs):
        with np.errstate(all="ignore"):
            return narrow(f(*[widen(x) for x in xs])) if t == "bfloat16" else f(*xs)
    return g


def compare(f):
    def g(t, *xs):
        with np.errstate(all="ignore"):
            return f(*[widen(x) if t == "bfloat16" else x for x in xs]).astype(np.uint8)
    return g


def int_pow(base, exp):
    """MLX's integer power: wraps, and 0 for a negative exponent (the case its logger reports)."""
    res, b, e = np.ones_like(base), base.copy(), np.maximum(exp, 0)
    while e.any():
        res = np.where(e & 1, res * b, res)
        e, b = e >> 1, b * b
    return np.where(exp < 0, 0, res).astype(base.dtype)


def c_mod(f):
    """Remainder with the divisor's sign, from a truncating f."""
    def g(x, y):
        r = f(x, y)
        return np.where((r != 0) & ((r < 0) != (y < 0)), r + y, r).astype(x.dtype)
    return g


BINARY = {
    "Add": fp(np.add), "Subtract": fp(np.subtract), "Multiply": fp(np.multiply), "Divide": fp(np.divide),
    "Maximum": fp(lambda x, y: np.where(np.isnan(x), x, np.where(x > y, x, y))),
    "Minimum": fp(lambda x, y: np.where(np.isnan(x), x, np.where(x < y, x, y))),
    "Remainder": fp(c_mod(np.fmod)), "Power": lambda t, x, y: int_pow(x, y),
    "Equal": compare(np.equal), "Less": compare(np.less), "GreaterEqual": compare(np.greater_equal),
    "NaNEqual": compare(lambda x, y: (x == y) | (np.isnan(x) & np.isnan(y))),
    "LogicalAnd": lambda t, x, y: ((x != 0) & (y != 0)).astype(np.uint8), "BitwiseXor": lambda t, x, y: x ^ y,
}
UNARY = {
    "Abs": fp(np.abs), "Negative": fp(np.negative), "Square": fp(lambda x: x * x), "Floor": fp(np.floor), "Ceil": fp(np.ceil),
    "Round": fp(np.rint),
    "LogicalNot": lambda t, x: (x == 0).astype(np.uint8), "BitwiseInvert": lambda t, x: ~x,
}
BINARY_CASES = [(op, t, t) for op in ("Add", "Subtract", "Multiply", "Divide", "Maximum", "Minimum") for t in ("float32", "float16", "bfloat16")] + [
    ("Remainder", "float32", "float32"), ("Remainder", "int32", "int32"), ("Power", "int32", "int32"), ("Add", "int64", "int64"),
    ("Multiply", "uint8", "uint8"), ("BitwiseXor", "uint32", "uint32"), ("LogicalAnd", "bool_", "bool_"), ("Equal", "float32", "bool_"),
    ("NaNEqual", "float16", "bool_"), ("Less", "bfloat16", "bool_"), ("GreaterEqual", "int64", "bool_")]
UNARY_CASES = [(op, t) for op in ("Abs", "Negative", "Square", "Floor", "Ceil", "Round") for t in ("float32", "float16", "bfloat16")] + [
    ("Negative", "int32"), ("LogicalNot", "bool_"), ("BitwiseInvert", "uint8")]
COPY_CASES = [("float16", "bfloat16"), ("bfloat16", "float16"), ("float32", "bfloat16"), ("bfloat16", "float32"), ("float32", "float16"),
              ("float16", "float32"), ("float32", "bool_"), ("bfloat16", "bool_"), ("uint8", "float32"), ("int64", "int32")]


def convert(x, t, u):
    """x of type t as type u; between half and bfloat through float, which holds both."""
    x = widen(x) if t == "bfloat16" else x
    with np.errstate(all="ignore"):
        if u == "bfloat16":
            return narrow(x.astype(np.float32))
        return (x != 0).astype(np.uint8) if u == "bool_" else x.astype(DTYPES[u])


def ref(v, dt):
    return np.array([v], dt)


class Rewrites(unittest.TestCase):
    def test_missing_template_arguments_take_their_defaults(self):
        bind = m2v_sweep.bind_targs
        unary_g = "typename T, typename U, typename Op, int N = 1, typename IdxT = int64_t"
        self.assertEqual(bind(unary_g, "half, half, Sin"), {"T": "half", "U": "half", "Op": "Sin", "N": "1", "IdxT": "int64_t"})
        self.assertEqual(bind(unary_g, "half, half, Sin, 4, int")["IdxT"], "int")
        self.assertEqual(bind("typename T, int N = WorkPerThread<T>::n", "half")["N"], "WorkPerThread<half>::n")
        # the text lands inside `index * N`, so an expression keeps its own precedence; a type is never parenthesised
        self.assertEqual(bind("typename T, int A, int N = A + 1", "half, 3")["N"], "(3 + 1)")
        self.assertEqual(bind("typename T, typename P = const T*", "half")["P"], "const half*")
        # unnamed parameters bind nothing; without the guard `typename = void` would replace every `typename`
        self.assertEqual(bind("typename T, typename = void, bool = true", "half"), {"T": "half"})
        self.assertEqual(bind("typename T", "half"), {"T": "half"})
        self.assertEqual(bind("typename T, typename = void, int N = 1", "half, void, 5"), {"T": "half", "N": "5"})

    def test_metal_spellings(self):
        f = m2v_sweep.mlx_elementwise_spellings
        self.assertEqual(f("constexpr os_log(constant char*, constant char *) constant {}"),
                         "constexpr os_log(constant const char*, constant const char *) constant {}")
        self.assertEqual(f("const constant char* s; constant char c = 1;"), "const constant char* s; constant char c = 1;")
        self.assertEqual(f("elem_to_loc<int>(\n  {4 * index.x, index.y, index.z}, shape)"), "elem_to_loc<int>(\n  uint3(4 * index.x, index.y, index.z), shape)")
        self.assertEqual(f("elem_to_loc_2_nd({x, y, z}, s)"), "elem_to_loc_2_nd(uint3(x, y, z), s)")
        self.assertEqual(f("other({x, y, z})"), "other({x, y, z})")
        self.assertEqual(f("static_cast<bfloat16_t>(x) + static_cast<half>(y) + static_cast<float>(z)"),
                         "metal::m2v_to_bfloat(x) + metal::m2v_to_half(y) + static_cast<float>(z)")
        helper = "template <typename U, typename T>\ninline U cast_to(T val) {\n  return static_cast<U>(val);\n}"
        self.assertEqual(f(helper), helper.replace("static_cast<U>", "metal::m2v_cast<U>"))
        by_ref = helper.replace("(T val)", "(thread T& val)")
        self.assertEqual(f(by_ref), by_ref)


    def test_float_literals_get_their_suffix(self):
        f = m2v_sweep.float_literals
        self.assertEqual(f("x * 0.1 + 1. - .5 + 2e-3 + 1.5E+2 + 0x1.8p3"), "x * 0.1f + 1.f - .5f + 2e-3f + 1.5E+2f + 0x1.8p3f")
        same = '1.0f 2.h 3e4f 0x1p3f 7 0x1e5 v.x a1.b "0.5 of %f" x1e5 0.0h'
        self.assertEqual(f(same), same)


class HostRun(unittest.TestCase):
    """What both layers that run code need: tools, a directory, and the pipeline set to them."""
    defs = ()

    @classmethod
    def setUpClass(cls):
        if np is None:
            cls.skip("numpy is missing")
        if platform.machine() != "x86_64" or not sys.platform.startswith("linux"):
            raise unittest.SkipTest("the IR runs on x86-64 Linux only")
        clang, opt, clspv = harness.tool("CLANG", "clang"), harness.tool("OPT", "opt"), harness.tool("CLSPV", "clspv")
        val = harness.tool("SPIRV_VAL", "spirv-val")
        harness.tool("CXX", "c++")
        r = subprocess.run([clang, "--version"], capture_output=True, text=True, check=False)
        major = int((re.search(r"version (\d+)", r.stdout) or [0, "0"])[1])
        if major < 20:
            cls.skip(f"clang {major} has no bfloat type for OpenCL")
        td = tempfile.TemporaryDirectory()
        cls.addClassCleanup(td.cleanup)
        cls.dir = pathlib.Path(td.name)
        patch = mock.patch.multiple(m2v_sweep, CLANG=clang, OPT=opt, CLSPV=clspv, SPIRV_VAL=val, M2V_DEFS=list(cls.defs))
        patch.start()
        cls.addClassCleanup(patch.stop)

    @staticmethod
    def skip(why):
        if os.environ.get("M2V_REQUIRE_E2E"):
            raise AssertionError(why)
        raise unittest.SkipTest(why)

    def same_bits(self, got, want, tag):
        nan = {"float32": np.isnan, "float16": np.isnan, "bfloat16": lambda x: (x & 0x7FFF) > 0x7F80}.get(tag, lambda x: np.zeros(x.shape, bool))
        u = f"u{got.dtype.itemsize}"
        self.assertEqual((got.dtype, got.shape), (want.dtype, want.shape))
        bad = np.flatnonzero((got.view(u) != want.view(u)) & ~(nan(got) & nan(want)))
        self.assertEqual(len(bad), 0, f"{len(bad)} of {got.size} differ, first at {bad[:1]}: got {got[bad[:3]]}, want {want[bad[:3]]}")


class Shim(HostRun):
    def elementwise(self, name, t, u, expr, x, grid=None, head=""):
        """b[i] = expr(a[i]) as a kernel of its own, run on x."""
        msl = self.dir / f"{name}.metal"
        msl.write_text(f"#include <metal_stdlib>\n{head}using namespace metal;\nkernel void {name}(device const {t}* a [[buffer(0)]], "
                       f"device {u}* b [[buffer(1)]], uint i [[thread_position_in_grid]]) {{ b[i] = {expr}; }}\n")
        out = np.zeros(len(x), {"float": "f4", "float4": "f4", "half": "f2", "bfloat": "u2"}[u])
        Kernel(msl, name, self.dir)((grid or len(x),), a=x, b=out)
        return out

    def test_abs_clears_the_sign_of_zero(self):
        for t, tag in (("float", "float32"), ("half", "float16"), ("bfloat", "bfloat16")):
            with self.subTest(type=t):
                x = values(tag, 20)
                self.same_bits(self.elementwise(f"abs_{t}", t, t, "abs(a[i])", x), UNARY["Abs"](tag, x), tag)
        with self.subTest(type="float4"):
            x = values("float32", 21)
            self.same_bits(self.elementwise("abs_float4", "float4", "float4", "abs(a[i])", x, len(x) // 4), np.abs(x), "float32")

    def test_narrowing_to_bfloat(self):
        x = values("float32", 22)
        self.same_bits(self.elementwise("narrow", "float", "bfloat", "bfloat(a[i])", x), narrow(x), "bfloat16")

    def test_bfloat_abs_and_neg_lower_to_bitwise_ops_without_rne_narrow(self):
        """bfloat abs() and unary negation compile to single 16-bit bitwise ops
        (OpBitwiseAnd / OpBitwiseXor) instead of widening to float and running
        the 10-instruction RNE + NaN narrow sequence."""
        dis = os.environ.get("SPIRV_DIS") or shutil.which("spirv-dis")
        for name, expr, want_op, spv_op in (
            ("bf_abs_opt", "abs(a[i])", UNARY["Abs"], "OpBitwiseAnd"),
            ("bf_neg_opt", "-a[i]", UNARY["Negative"], "OpBitwiseXor"),
        ):
            with self.subTest(name=name):
                x = values("bfloat16", 24)
                msl = self.dir / f"{name}.metal"
                msl.write_text(
                    f"#include <metal_stdlib>\nusing namespace metal;\n"
                    f"kernel void {name}(device const bfloat* a [[buffer(0)]], "
                    f"device bfloat* b [[buffer(1)]], uint i [[thread_position_in_grid]]) {{ b[i] = {expr}; }}\n"
                )
                out = np.zeros(len(x), "u2")
                k = Kernel(msl, name, self.dir)
                k((len(x),), a=x, b=out)
                self.same_bits(out, want_op("bfloat16", x), "bfloat16")
                ir = k.paths["ll"].read_text()
                self.assertNotIn("select i1", ir)
                if dis and (os.path.isabs(dis) and pathlib.Path(dis).exists() or shutil.which(dis)):
                    spv_txt = subprocess.run(
                        [dis, "--no-color", str(k.paths["spv"])],
                        capture_output=True, text=True, check=True,
                    ).stdout
                    self.assertIn(spv_op, spv_txt)
                    self.assertNotIn("OpFNegate", spv_txt)
                    self.assertNotIn(" FAbs ", spv_txt)
                    self.assertNotIn("OpSelect", spv_txt)

    def test_bfloat_classify_and_relu_lower_to_i16_without_float_widen_or_narrow(self):
        """bfloat isnan/isinf/isfinite and ReLU (x > 0 ? x : 0) match NumPy on
        all 65,536 bit patterns while emitting pure 16-bit integer ops without
        float widening, OpIsNan/OpIsInf, or the 10-instruction RNE narrow."""
        dis = os.environ.get("SPIRV_DIS") or shutil.which("spirv-dis")
        x = values("bfloat16", 25)
        xf = widen(x)
        # Classification kernels -> uint8 output
        for name, expr, want in (
            ("bf_isnan_opt", "isnan(a[i]) ? 1u : 0u", np.isnan(xf).astype(np.uint8)),
            ("bf_isinf_opt", "isinf(a[i]) ? 1u : 0u", np.isinf(xf).astype(np.uint8)),
            ("bf_isfinite_opt", "isfinite(a[i]) ? 1u : 0u", np.isfinite(xf).astype(np.uint8)),
        ):
            with self.subTest(name=name):
                msl = self.dir / f"{name}.metal"
                msl.write_text(
                    f"#include <metal_stdlib>\nusing namespace metal;\n"
                    f"kernel void {name}(device const bfloat* a [[buffer(0)]], "
                    f"device uchar* b [[buffer(1)]], uint i [[thread_position_in_grid]]) {{ b[i] = {expr}; }}\n"
                )
                out = np.zeros(len(x), "u1")
                k = Kernel(msl, name, self.dir)
                k((len(x),), a=x, b=out)
                self.same_bits(out, want, "bool_")
                ir = k.paths["ll"].read_text()
                self.assertNotIn("fcmp ", ir)
                if dis and (os.path.isabs(dis) and pathlib.Path(dis).exists() or shutil.which(dis)):
                    spv_txt = subprocess.run(
                        [dis, "--no-color", str(k.paths["spv"])],
                        capture_output=True, text=True, check=True,
                    ).stdout
                    self.assertNotIn("OpIsNan", spv_txt)
                    self.assertNotIn("OpIsInf", spv_txt)
        # ReLU kernel: bfloat(a[i] > bfloat(0) ? a[i] : bfloat(0))
        with self.subTest(name="bf_relu_opt"):
            msl = self.dir / "bf_relu_opt.metal"
            msl.write_text(
                "#include <metal_stdlib>\nusing namespace metal;\n"
                "kernel void bf_relu_opt(device const bfloat* a [[buffer(0)]], "
                "device bfloat* b [[buffer(1)]], uint i [[thread_position_in_grid]]) "
                "{ bfloat v = a[i]; b[i] = (v > bfloat(0.0f)) ? v : bfloat(0.0f); }\n"
            )
            out = np.zeros(len(x), "u2")
            k = Kernel(msl, "bf_relu_opt", self.dir)
            k((len(x),), a=x, b=out)
            want_relu = np.where(xf > 0.0, x, np.uint16(0)).astype(np.uint16)
            self.same_bits(out, want_relu, "bfloat16")
            ir = k.paths["ll"].read_text()
            self.assertNotIn("fcmp ", ir)
            self.assertNotIn("lshr ", ir)
            if dis and (os.path.isabs(dis) and pathlib.Path(dis).exists() or shutil.which(dis)):
                spv_txt = subprocess.run(
                    [dis, "--no-color", str(k.paths["spv"])],
                    capture_output=True, text=True, check=True,
                ).stdout
                self.assertNotIn("OpFOrdGreaterThan", spv_txt)
                self.assertNotIn("OpFOrdLessThan", spv_txt)

    def test_logging_is_accepted_and_writes_nothing(self):
        # what MLX's logging.h selects for Metal 3.2 and later
        head = '#include <metal_logging>\nconstant metal::os_log logger("mlx", "test");\n'
        x = values("float32", 23)
        got = self.elementwise("logging", "float", "float", 'a[i]; if (a[i] < 0) logger.log_debug("negative %f", a[i])', x, head=head)
        self.same_bits(got, x, "float32")

    def test_a_literal_without_a_suffix_is_a_float(self):
        a = values("float32", 1)
        with np.errstate(all="ignore"):
            want, double = a * np.float32(0.1), (a.astype(np.float64) * 0.1).astype(np.float32)
        self.same_bits(self.elementwise("literals", "float", "float", "a[i] * 0.1", a), want, "float32")
        # clang's own flag for this loses its effect when a template is instantiated
        head = "template <typename T> T tenth(T x) { return x * 0.1; }\n"
        self.same_bits(self.elementwise("literals_in_a_template", "float", "float", "tenth(a[i])", a, head=head), want, "float32")
        finite = np.isfinite(a)
        self.assertGreater(np.count_nonzero(want[finite] != double[finite]), 100, "these inputs do not tell float from double")


class Kernels(HostRun):
    defs = ("-DM2V_MLX_TREE",)
    FILES = ("binary", "binary_two", "unary", "ternary", "copy")
    kernel_class = Kernel

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        src = os.environ.get("MLX_SRC")
        if not src:
            cls.skip("MLX_SRC names no MLX checkout")
        cls.work = cls.dir / "work"
        cls.work.mkdir()
        with mock.patch.dict(os.environ, CLANG=m2v_sweep.CLANG):
            _, bad = mlx_core_run.expand(pathlib.Path(src).resolve(), cls.work, only={f"{f}.metal" for f in cls.FILES})
        if bad:
            raise AssertionError(bad)

    def check(self, family, cases):
        """cases: (kernel name, function(kernel) that runs it and compares)."""
        msl = self.work / f"{family}.metal.metal"
        with cf.ThreadPoolExecutor(os.cpu_count() or 2) as ex:
            built = [(name, body, ex.submit(self.kernel_class, msl, name, self.dir)) for name, body in cases]
            for name, body, k in built:
                with self.subTest(kernel=name):
                    body(k.result())

    def test_binary(self):
        def case(op, t, u):
            def body(k):
                x, y = values(t, 1), values(t, 2)
                if op == "Remainder" and t == "int32":
                    y = np.where((y == 0) | (y == -1), 3, y).astype(y.dtype)  # x % 0 and INT_MIN % -1 are undefined
                if op == "Power":
                    y = (y % 13 - 3).astype(y.dtype)
                out = np.zeros(len(x), DTYPES[u])
                with np.errstate(all="ignore"):
                    want = BINARY[op](t, x, y)
                k((len(x),), a=x, b=y, c=out, size=ref(len(x), np.uint32))
                self.same_bits(out, want, u)
            return f"vv_{op}{t}", body
        self.check("binary", [case(*c) for c in BINARY_CASES])

    def test_unary(self):
        def case(op, t):
            def body(k):
                x = values(t, 3)
                out = np.zeros(len(x), DTYPES[t])
                with np.errstate(all="ignore"):
                    want = UNARY[op](t, x)
                k((len(x),), **{"in": x, "out": out, "size": ref(len(x), np.uint32)})
                self.same_bits(out, want, t)
            return f"v_{op}{t}{t}", body
        self.check("unary", [case(*c) for c in UNARY_CASES])

    def test_copy(self):
        def case(t, u):
            def body(k):
                x = values(t, 4)
                out = np.zeros(len(x), DTYPES[u])
                k((len(x),), src=x, dst=out, size=ref(len(x), np.uint32))
                self.same_bits(out, convert(x, t, u), u)
            return f"v_copy{t}{u}", body
        self.check("copy", [case(*c) for c in COPY_CASES])

    def test_ternary_and_binary_two(self):
        def select(t):
            def body(k):
                c, x, y = values("bool_", 5, 6000), values(t, 6)[:6000], values(t, 7)[:6000]
                out = np.zeros(6000, DTYPES[t])
                k((6000,), a=c, b=x, c=y, d=out, size=ref(6000, np.uint32))
                self.same_bits(out, np.where(c != 0, x, y), t)
            return f"v_Select{t}", body
        self.check("ternary", [select(t) for t in ("float32", "float16", "bfloat16", "int64")])

        def divmod_(k):
            x, y = values("int32", 8), values("int32", 9)
            y = np.where((y == 0) | (y == -1), 5, y).astype(y.dtype)
            q, r = np.zeros_like(x), np.zeros_like(x)
            k((len(x),), a=x, b=y, c=q, d=r, size=ref(len(x), np.uint32))
            self.same_bits(q, x // y, "int32")
            self.same_bits(r, x - (x // y) * y, "int32")
        self.check("binary_two", [("vv_DivModint32", divmod_)])

    def test_strided_shapes(self):
        """The g kernels, whose positions come from defaulted template parameters and braced uint3 arguments."""
        shape = (2, 3, 4, 5)
        size = int(np.prod(shape))

        def layout(perm, dims=shape):
            """Element strides of a dense array whose axes were permuted, so that no axis is laid out in order."""
            st, step = [0] * len(dims), 1
            for ax in reversed(perm):
                st[ax], step = step, step * dims[ax]
            return np.array(st, np.int64)

        def view(x, st, dims=shape):
            return np.lib.stride_tricks.as_strided(x, dims, st * x.itemsize)

        sa, sb = layout((3, 1, 0, 2)), layout((2, 0, 3, 1))

        def gn(op, t, n):
            def body(k):
                x, y = values(t, 10)[:size].copy(), values(t, 11)[:size].copy()
                out = np.zeros(size, DTYPES[t])
                k((-(-shape[3] // n), shape[2], shape[0] * shape[1]), a=x, b=y, c=out, shape=np.array(shape, np.int32), a_strides=sa, b_strides=sb,
                  ndim=ref(4, np.int32))
                self.same_bits(out, BINARY[op](t, view(x, sa).copy(), view(y, sb).copy()).ravel(), t)
            return body

        def g3(k):
            dims = shape[1:]
            s3, s4, n = layout((2, 0, 1), dims), layout((1, 2, 0), dims), int(np.prod(dims))
            x, y = values("bfloat16", 12)[:n].copy(), values("bfloat16", 13)[:n].copy()
            out = np.zeros(n, np.uint16)
            k((5, 4, 3), a=x, b=y, c=out, a_strides=s3, b_strides=s4)
            self.same_bits(out, BINARY["Multiply"]("bfloat16", view(x, s3, dims).copy(), view(y, s4, dims).copy()).ravel(), "bfloat16")

        self.check("binary", [("gn2_Addfloat32", gn("Add", "float32", 2)), ("gn4large_Subtractbfloat16", gn("Subtract", "bfloat16", 4)),
                              ("g3_Multiplybfloat16", g3)])

        def copy_gn2(k):
            x = values("float16", 14)[:size].copy()
            out = np.zeros(size, np.uint16)
            k((3, 4, 6), src=x, dst=out, src_shape=np.array(shape, np.int32), src_strides=sa, ndim=ref(4, np.int32))
            self.same_bits(out, convert(view(x, sa).copy(), "float16", "bfloat16").ravel(), "bfloat16")
        self.check("copy", [("gn2_copyfloat16bfloat16", copy_gn2)])

        def neg_gn1(k):
            x = values("int32", 15)[:size].copy()
            out = np.zeros(size, np.int32)
            with np.errstate(all="ignore"):
                want = -view(x, sa).copy()
            k((5, 4, 6), **{"in": x, "out": out, "in_shape": np.array(shape, np.int32), "in_strides": sa, "ndim": ref(4, np.int32)})
            self.same_bits(out, want.ravel(), "int32")
        self.check("unary", [("gn1_Negativeint32int32", neg_gn1)])


if __name__ == "__main__":
    unittest.main()
