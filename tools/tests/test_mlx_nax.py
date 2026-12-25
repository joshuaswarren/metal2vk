#!/usr/bin/env python3
"""MLX's NAX kernels (Metal 4 cooperative tensors), run on this machine and compared with NumPy in every bit.

These kernels multiply 16x16 tiles that a simdgroup of 32 lanes holds between them, so one lane alone computes nothing. The
runtime here runs a whole threadgroup: each lane is a coroutine, and a barrier or a shuffle hands over to the next lane until
all lanes that take part have arrived. A lane that leaves while others wait is reported as a deadlock.

The inputs are small integers and the scales powers of two. Every partial sum is then exact in float32, in any order, and the
reference is an integer matrix product rounded once to the output type. That checks which elements are multiplied, added and
stored where. It does not check how a device rounds, and it runs the IR clspv compiles, not clspv's own SPIR-V.

Tools and MLX_SRC as in test_mlx_elementwise.py; a missing one skips, or fails when M2V_REQUIRE_E2E is set.
"""
import ctypes
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import test_mlx_elementwise as base  # noqa: E402

np = base.np

RUNTIME = r"""
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include <ucontext.h>
#define AS(sym) __asm__(sym)
extern "C" void @NAME@(@PARAMS@);
enum { SG = 32, STACK = 512 * 1024 };
struct Lane { ucontext_t ctx; bool done; };
struct Gate { unsigned arrived, turn; };
static std::vector<Lane> lanes;
static std::vector<char> stacks;
static ucontext_t scheduler;
static unsigned cur, group[3], groups[3], size[3];
static unsigned long moves;
static Gate all, sub[64];
static unsigned long slot[64][SG];
static void** a;
static const char* fault;

static void yield() { swapcontext(&lanes[cur].ctx, &scheduler); }
static void gate(Gate& g, unsigned n) {
  const unsigned turn = g.turn;
  moves++;
  if (++g.arrived == n) { g.arrived = 0; g.turn++; return; }
  while (g.turn == turn) yield();
}
static void lane() { @NAME@(@ARGS@); lanes[cur].done = true; moves++; }

unsigned m2v_grp(unsigned d) AS("_Z12get_group_idj");
unsigned m2v_grp(unsigned d) { return d < 3 ? group[d] : 0; }
unsigned m2v_lin() AS("_Z19get_local_linear_idv");
unsigned m2v_lin() { return cur; }
unsigned m2v_size(unsigned d) AS("_Z14get_local_sizej");
unsigned m2v_size(unsigned d) { return d < 3 ? size[d] : 1; }
unsigned m2v_lid(unsigned d) AS("_Z12get_local_idj");
unsigned m2v_lid(unsigned d) { return d == 0 ? cur % size[0] : d == 1 ? cur / size[0] % size[1] : d == 2 ? cur / size[0] / size[1] : 0; }
unsigned m2v_groups(unsigned d) AS("_Z14get_num_groupsj");
unsigned m2v_groups(unsigned d) { return d < 3 ? groups[d] : 1; }
unsigned m2v_gid(unsigned d) AS("_Z13get_global_idj");
unsigned m2v_gid(unsigned d) { return m2v_grp(d) * m2v_size(d) + m2v_lid(d); }
unsigned m2v_gsize(unsigned d) AS("_Z15get_global_sizej");
unsigned m2v_gsize(unsigned d) { return m2v_groups(d) * m2v_size(d); }
unsigned m2v_sgs() AS("_Z18get_num_sub_groupsv");
unsigned m2v_sgs() { return (lanes.size() + SG - 1) / SG; }
unsigned m2v_sg() AS("_Z16get_sub_group_idv");
unsigned m2v_sg() { return cur / SG; }
unsigned m2v_lane() AS("_Z22get_sub_group_local_idv");
unsigned m2v_lane() { return cur % SG; }
unsigned m2v_width() AS("_Z18get_sub_group_sizev");
unsigned m2v_width() { return SG; }
void m2v_bar(unsigned) AS("_Z7barrierj");
void m2v_bar(unsigned) { gate(all, lanes.size()); }
void m2v_sbar(unsigned) AS("_Z17sub_group_barrierj");
void m2v_sbar(unsigned) { gate(sub[cur / SG], SG); }
// Every lane of the simdgroup puts x down; then each reads what f(all the values) picks or combines.
template <typename T, typename F> static T exchange(T x, F f) {
  const unsigned s = cur / SG;
  if ((s + 1) * SG > lanes.size()) fault = "a simdgroup is not full";
  memcpy(&slot[s][cur % SG], &x, sizeof(T));
  gate(sub[s], SG);
  T all[SG];
  for (unsigned i = 0; i < SG; i++) memcpy(&all[i], &slot[s][i], sizeof(T));
  gate(sub[s], SG);
  return f(all);
}
template <typename T> static T shuffle(T x, unsigned from) {
  if (from >= SG) { fault = "a shuffle reads a lane that does not exist"; from = 0; }
  return exchange(x, [=](const T* v) { return v[from]; });
}
#define SHUFFLES(T, M) \
  T m2v_shuffle(T, unsigned) AS("_Z17sub_group_shuffle" M "j"); T m2v_shuffle(T x, unsigned from) { return shuffle(x, from); } \
  T m2v_shuffle_xor(T, unsigned) AS("_Z21sub_group_shuffle_xor" M "j"); T m2v_shuffle_xor(T x, unsigned m) { return shuffle(x, cur % SG ^ m); }
#define REDUCTION(T, M, NAME, STEP) \
  T m2v_##NAME(T) AS("_Z20sub_group_reduce_" #NAME M); \
  T m2v_##NAME(T x) { return exchange(x, [](const T* v) { T r = v[0]; for (unsigned i = 1; i < SG; i++) r = STEP; return r; }); }
#define REDUCTIONS(T, M) REDUCTION(T, M, add, r + v[i]) REDUCTION(T, M, min, std::min(r, v[i])) REDUCTION(T, M, max, std::max(r, v[i]))
SHUFFLES(float, "f") SHUFFLES(int, "i") SHUFFLES(unsigned, "j") SHUFFLES(long, "l") SHUFFLES(unsigned long, "m")
REDUCTIONS(float, "f") REDUCTIONS(int, "i") REDUCTIONS(unsigned, "j")
int m2v_any(int) AS("_Z13sub_group_anyi");
int m2v_any(int x) { return exchange(x, [](const int* v) { return int(std::any_of(v, v + SG, [](int b) { return b != 0; })); }); }
int m2v_all(int) AS("_Z13sub_group_alli");
int m2v_all(int x) { return exchange(x, [](const int* v) { return int(std::all_of(v, v + SG, [](int b) { return b != 0; })); }); }
typedef unsigned m2v_u4 __attribute__((vector_size(16)));
m2v_u4 m2v_ballot(int) AS("_Z16sub_group_balloti");
m2v_u4 m2v_ballot(int x) {
  static_assert(SG == 32, "one word holds the votes");
  return m2v_u4{exchange(unsigned(x != 0), [](const unsigned* v) { unsigned b = 0; for (unsigned i = 0; i < SG; i++) b |= v[i] << i; return b; }), 0, 0, 0};
}
unsigned m2v_popcount(unsigned) AS("_Z8popcountj");
unsigned m2v_popcount(unsigned x) { return __builtin_popcount(x); }
int m2v_isnan(float) AS("_Z5isnanf");
int m2v_isnan(float x) { return std::isnan(x); }
int m2v_isnan(_Float16) AS("_Z5isnanDh");
int m2v_isnan(_Float16 x) { return std::isnan((float)x); }
float m2v_fma(float, float, float) AS("_Z3fmafff");
float m2v_fma(float x, float y, float z) { return std::fma(x, y, z); }
int m2v_min(int, int) AS("_Z3minii");
int m2v_min(int x, int y) { return std::min(x, y); }
int m2v_max(int, int) AS("_Z3maxii");
int m2v_max(int x, int y) { return std::max(x, y); }

extern "C" const char* run_groups(unsigned nx, unsigned ny, unsigned nz, unsigned sx, unsigned sy, void** args) {
  a = args; fault = nullptr;
  groups[0] = nx; groups[1] = ny; groups[2] = nz; size[0] = sx; size[1] = sy; size[2] = 1;
  const unsigned count = sx * sy;
  lanes.resize(count); stacks.resize(size_t(count) * STACK);
  for (group[2] = 0; group[2] < nz; group[2]++)
    for (group[1] = 0; group[1] < ny; group[1]++)
      for (group[0] = 0; group[0] < nx; group[0]++) {
        all = {}; for (Gate& g : sub) g = {};
        for (unsigned i = 0; i < count; i++) {
          lanes[i].done = false;
          getcontext(&lanes[i].ctx);
          lanes[i].ctx.uc_stack.ss_sp = &stacks[size_t(i) * STACK];
          lanes[i].ctx.uc_stack.ss_size = STACK;
          lanes[i].ctx.uc_link = &scheduler;
          makecontext(&lanes[i].ctx, lane, 0);
        }
        for (bool left = true; left;) {
          const unsigned long before = moves;
          left = false;
          for (cur = 0; cur < count; cur++)
            if (!lanes[cur].done) { left = true; swapcontext(&scheduler, &lanes[cur].ctx); }
          if (left && moves == before) return "deadlock: a lane left while others wait at a barrier or shuffle";
        }
      }
  return fault;
}
"""


class Threadgroups(base.Kernel):
    """A kernel run by whole threadgroups of `size` lanes, a number or (x, y)."""
    runtime = RUNTIME

    def __call__(self, groups, size, **buffers):
        if sorted(buffers) != sorted(self.args):
            raise AssertionError(f"the kernel's arguments are {self.args}, not {sorted(buffers)}")
        ptrs = (ctypes.c_void_p * len(self.args))(*[buffers[a].ctypes.data for a in self.args])
        self.lib.run_groups.restype = ctypes.c_char_p
        fault = self.lib.run_groups(*[ctypes.c_uint(g) for g in (*groups, *(size if isinstance(size, tuple) else (size, 1)))], ptrs)
        if fault:
            raise AssertionError(fault.decode())


def store(x, t):
    """Exact values to the raw array of a type: float32, float16, or the bits of bfloat16."""
    x = np.asarray(x, np.float64)
    if (x.astype(np.float32) != x).any():
        raise AssertionError("the reference does not fit float32")
    f = x.astype(np.float32)
    return np.ascontiguousarray({"float": f, "float32": f, "float16": f.astype(np.float16), "float16_t": f.astype(np.float16)}[t] if "bfloat" not in t
                                else base.narrow(f))


def pack(codes, bits):
    """Quantized codes, each row packed from its lowest bit on, as MLX stores them."""
    shifts = np.arange(bits, dtype=np.uint8)
    return np.packbits((codes[..., None].astype(np.uint8) >> shifts & 1).reshape(len(codes), -1), axis=1, bitorder="little").copy()


def ceil(a, b):
    return -(-a // b)


GUARD = 64  # elements behind the output that must stay as they were


class Rewrites(unittest.TestCase):
    """On text; needs no tools."""

    def test_bool_constants_are_stored_as_bytes(self):
        rewrite = base.m2v_sweep.bool_constant_storage
        head = "@align_K.const = private unnamed_addr addrspace(2) constant "
        self.assertEqual(rewrite(f"{head}i1 false, align 1\n{head}i1 true, align 1\n"), f"{head}i8 0, align 1\n{head}i8 1, align 1\n")
        same = f"{head}i8 0, align 1\n@t = constant i16 1\n  %1 = select i1 %0, i1 false, i1 true\n  store i1 false, ptr %2\n"
        self.assertEqual(rewrite(same), same)


class Nax(base.Kernels):
    FILES = ("quantized_nax", "fp_quantized_nax", "steel/gemm/kernels/steel_gemm_fused_nax")

    # the elementwise cases belong to the module this one borrows from
    test_binary = test_unary = test_copy = test_ternary_and_binary_two = test_strided_shapes = None

    kernel_class = Threadgroups

    def output(self, m, n, t):
        dt = np.uint16 if "bfloat" in t else {"float": np.float32, "float32": np.float32}.get(t, np.float16)
        return np.full(m * n + GUARD, 77, dt)

    def matches(self, got, want, t):
        want = store(want, t).ravel()
        self.assertTrue((got[len(want):] == 77).all(), "the kernel wrote past its output")
        tag = "bfloat16" if "bfloat" in t else "float32" if t in ("float", "float32") else "float16"
        self.same_bits(got[:len(want)], want, tag)

    def quantized(self, name, t, bits, transpose, m, n, k, weights, extra):
        """x (m, k) times weights (n, k) as rows when transpose, else (k, n). MLX dispatches these for K % 64 == 0 only."""
        def body(kernel):
            rng = np.random.default_rng(m * 7919 + n * 31 + bits)
            x = rng.integers(-4, 5, (m, k))
            w, buffers = weights(rng, (n, k) if transpose else (k, n), t, bits)
            out = self.output(m, n, t)
            none = np.zeros(4, np.int64)
            batch = {b: none for b in ("x_batch_ndims", "x_shape", "x_strides", "w_batch_ndims", "w_shape", "w_strides", "s_strides", *extra)}
            kernel((ceil(n, 64), ceil(m, 64), 1), 128, x=store(x, t), y=out, K=base.ref(k, np.int32), N=base.ref(n, np.int32),
                   M=base.ref(m, np.int32), **buffers, **batch)
            self.matches(out, x @ (w.T if transpose else w), t)
        return name, body

    @staticmethod
    def affine(rng, shape, t, bits):
        """Weights scale * code - scale * 2^(bits - 1): 8 significant bits at most, exact in bfloat."""
        codes = rng.integers(0, 2**bits, shape)
        scale = rng.choice([0.5, 1.0, 2.0], (shape[0], shape[1] // 64))
        full = np.repeat(scale, 64, axis=1)
        w = full * codes - full * 2**(bits - 1)
        return w, {"w": pack(codes, bits), "scales": store(scale, t), "biases": store(-scale * 2**(bits - 1), t)}

    def test_affine(self):
        cases = []
        for t, bits, transpose, m, n, k in (("float", 4, True, 70, 128, 128), ("float", 4, True, 64, 70, 64), ("float", 8, True, 33, 64, 128),
                                            ("float", 2, True, 5, 65, 192), ("float16_t", 4, True, 70, 64, 128), ("bfloat16_t", 4, True, 70, 100, 128),
                                            ("bfloat16_t", 8, True, 17, 64, 64), ("float", 4, False, 70, 128, 128), ("bfloat16_t", 4, False, 40, 64, 64)):
            aligned = f"_alN_{'true' if n % 64 == 0 else 'false'}" if transpose else ""
            name = f"affine_qmm_{'t' if transpose else 'n'}_nax_{t}_gs_64_b_{bits}_bm64_bn64_bk64_wm2_wn2{aligned}_batch_0"
            cases.append(self.quantized(name, t, bits, transpose, m, n, k, self.affine, ("b_strides",)))
        self.check("quantized_nax", cases)

    @staticmethod
    def nvfp4(rng, shape, t, bits):
        """4-bit floats (sign, two exponent bits, one mantissa bit) with an 8-bit float scale per 16 of them."""
        codes = rng.integers(0, 16, shape)
        magnitude = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])[codes & 7]
        power = rng.integers(-2, 3, (shape[0], shape[1] // 16))
        scale = np.repeat(2.0**power, 16, axis=1)
        w = np.where(codes & 8, -magnitude, magnitude) * scale
        return w, {"w": pack(codes, 4), "scales": ((power + 7) << 3).astype(np.uint8)}

    def test_nvfp4(self):
        cases = []
        for t, m, n, k in (("float", 70, 128, 128), ("float", 20, 70, 64), ("bfloat16_t", 65, 64, 64)):
            name = f"nvfp4_qmm_t_nax_{t}_gs_16_b_4_bm64_bn64_bk64_wm2_wn2_alN_{'true' if n % 64 == 0 else 'false'}_batch_0"
            cases.append(self.quantized(name, t, 4, True, m, n, k, self.nvfp4, ()))
        self.check("fp_quantized_nax", cases)

    def test_fused_gemm(self):
        def case(t, ta, tb, m, n, k):
            def body(kernel):
                rng = np.random.default_rng(m + n + k)
                x, y = rng.integers(-9, 10, (m, k)), rng.integers(-9, 10, (k, n))
                lhs, rhs = x.T if ta else x, y.T if tb else y
                params = np.zeros(1, np.dtype([(f, "i4") for f in ("M", "N", "K", "lda", "ldb", "ldd", "tiles_n", "tiles_m")]
                                              + [(f, "i8") for f in ("batch_a", "batch_b", "batch_d")]
                                              + [(f, "i4") for f in ("swizzle_log", "k_iterations", "batch_ndim", "pad")]))
                for f, v in dict(M=m, N=n, K=k, lda=lhs.shape[1], ldb=rhs.shape[1], ldd=n, tiles_n=ceil(n, 64), tiles_m=ceil(m, 64),
                                 k_iterations=k // 256).items():
                    params[f] = v
                out = self.output(m, n, t)
                none = np.zeros(4, np.int64)
                kernel((ceil(n, 64), ceil(m, 64), 1), 128, A=store(lhs, t), B=store(rhs, t), C=none, D=out, params=params, addmm_params=none,
                       batch_shape=none, batch_strides=none)
                self.matches(out, x @ y, t)
            return f"steel_gemm_fused_nax_{'t' if ta else 'n'}{'t' if tb else 'n'}_{t}_{t}_bm64_bn64_bk256_wm2_wn2", body
        self.check("steel__gemm__kernels__steel_gemm_fused_nax", [
            case("float32", False, False, 70, 90, 300), case("float32", True, False, 64, 40, 32), case("float32", False, True, 33, 64, 50),
            case("bfloat16", True, True, 40, 70, 90), case("bfloat16", False, False, 64, 64, 256)])


if __name__ == "__main__":
    unittest.main()
