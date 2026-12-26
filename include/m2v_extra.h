// m2v_extra.h: Metal features the bulk sweep (sweep/results/FEATURES.md) found missing. Included at the end of metal_stdlib.
#pragma once

// OpenCL C++ reserves `local` and `global` as address-space keywords, while Metal code uses them as variable names (uzu's
// threadgroup_reduce.h does). The macros apply to every file included after the shim, so C++ for OpenCL code that spells the address
// spaces without the leading underscores does not compile through this shim; Metal never spells them that way.
#define local m2v_local
#define global m2v_global

namespace metal {

// ---- barriers: mem_flags combine with | ----
constexpr mem_flags operator|(mem_flags a, mem_flags b) { return (mem_flags)((int)a | (int)b); }
constexpr mem_flags operator&(mem_flags a, mem_flags b) { return (mem_flags)((int)a & (int)b); }

// ---- thread fences with a scope (Metal 3.2) ----
// A fence orders this thread's accesses to the memory `f` names against the threads in `scope`. It does not wait for another thread,
// so it is OpenCL's atomic_work_item_fence (SPIR-V OpMemoryBarrier), not barrier(): a kernel may take a fence in one thread only
// (`if (last) atomic_thread_fence(...)`), and a control barrier that part of a threadgroup never reaches is undefined.
// A fence against the thread itself orders nothing, and neither does a relaxed one (Vulkan rejects it) or one that names no memory.
enum thread_scope { thread_scope_thread = 0, thread_scope_simdgroup = 1, thread_scope_threadgroup = 2, thread_scope_device = 3 };
METAL_FUNC void atomic_thread_fence(mem_flags f, memory_order order, thread_scope scope = thread_scope_device) {
  if (scope == thread_scope_thread || order == memory_order_relaxed) return;
  const cl_mem_fence_flags flags = (((int)f & mem_device) ? CLK_GLOBAL_MEM_FENCE : 0) |
                                   (((int)f & (mem_threadgroup | mem_threadgroup_imageblock)) ? CLK_LOCAL_MEM_FENCE : 0);
  if (flags == 0) return;
  atomic_work_item_fence(flags, order, scope == thread_scope_device ? memory_scope_device
                                       : scope == thread_scope_threadgroup ? memory_scope_work_group : memory_scope_sub_group);
}

// ---- coherent(device) (Metal 3.2): memory operations on the buffer are visible to threads of other threadgroups once they are
// synchronized. The qualifier is part of no OpenCL type, so it expands to nothing here; the sweep reads it from the entry's
// parameters and decorates the buffer `Coherent` in the module (sweep/spv_coherent.py). coherent(group) is Metal's default.
#define coherent(scope)

// ---- integer bit functions (Metal integer functions with no OpenCL spelling) ----
template <typename T> METAL_FUNC T extract_bits(T v, uint offset, uint bits) {
  if (bits == 0u) return T(0);
  const uint w = sizeof(T) * 8u;
  const T shifted = (T)(v >> offset);
  if (__is_signed(T)) {  // arithmetic shift sign-extends from the top of the field
    const uint s = w - bits;
    return (T)((T)(shifted << s) >> s);
  }
  return bits >= w ? shifted : (T)(shifted & (T)(((T)1 << bits) - (T)1));
}
template <typename T> METAL_FUNC T insert_bits(T base, T insert, uint offset, uint bits) {
  if (bits == 0u) return base;
  const T mask = bits >= sizeof(T) * 8u ? (T)~(T)0 : (T)(((T)1 << bits) - (T)1);
  return (T)((base & (T)~(mask << offset)) | ((insert & mask) << offset));
}
// OpenCL has popcount as a global function; Metal code may also write metal::popcount. Same type in and out in both.
template <typename T> METAL_FUNC T popcount(T x) { return ::popcount(x); }
METAL_FUNC uint reverse_bits(uint x) {
  x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
  x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
  x = ((x >> 4) & 0x0f0f0f0fu) | ((x & 0x0f0f0f0fu) << 4);
  x = ((x >> 8) & 0x00ff00ffu) | ((x & 0x00ff00ffu) << 8);
  return (x >> 16) | (x << 16);
}

// ---- scalar math ----
template <typename T> METAL_FUNC T sign(T x) { return ::sign(x); }
namespace precise {
METAL_FUNC float divide(float a, float b) { return a / b; }
}
namespace fast {
METAL_FUNC float divide(float a, float b) { return native_divide(a, b); }
}
template <> struct numeric_limits<bool> { static constexpr bool max() { return true; } static constexpr bool min() { return false; } };

// ---- subgroup shuffles up/down ----
// The portable fallback uses an absolute shuffle and makes out-of-range lanes
// keep their own value, although Metal leaves those results undefined.
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_down(T x, ushort d) {
  const uint l = get_sub_group_local_id();
  return m2v_shuffle(x, l + d < (uint)get_sub_group_size() ? l + d : l);
}
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_up(T x, ushort d) {
  const uint l = get_sub_group_local_id();
  return m2v_shuffle(x, l >= d ? l - d : l);
}
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_down(V x, ushort d) {
  V r;
  for (int i = 0; i < m2v_count<V>::value; i++) r[i] = simd_shuffle_down(x[i], d);
  return r;
}
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_up(V x, ushort d) {
  V r;
  for (int i = 0; i < m2v_count<V>::value; i++) r[i] = simd_shuffle_up(x[i], d);
  return r;
}

#ifdef M2V_NATIVE_RELATIVE_SHUFFLE
// Use only on devices that expose VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT.
// Metal and SPIR-V both leave reads of out-of-range or inactive lanes undefined.
// Native vectors go into one SPIR-V operation rather than one scalar shuffle
// per component. The producer consumes these declarations (no library call).
#define M2V_RELATIVE_SHUFFLE(T, TAG)                                                                                     \
  extern "C" T m2v_relative_shuffle_up_##TAG(T, uint) __attribute__((convergent, const));                                 \
  extern "C" T m2v_relative_shuffle_down_##TAG(T, uint) __attribute__((convergent, const));                               \
  METAL_FUNC T simd_shuffle_up(T x, ushort d) { return m2v_relative_shuffle_up_##TAG(x, (uint)d); }                        \
  METAL_FUNC T simd_shuffle_down(T x, ushort d) { return m2v_relative_shuffle_down_##TAG(x, (uint)d); }
M2V_RELATIVE_SHUFFLE(float, f32)
M2V_RELATIVE_SHUFFLE(float2, f32x2)
M2V_RELATIVE_SHUFFLE(float3, f32x3)
M2V_RELATIVE_SHUFFLE(float4, f32x4)
#undef M2V_RELATIVE_SHUFFLE
#endif

// ---- simd reductions and scans for every arithmetic type, bfloat, and vectors ----
// M2V_MLX_TREE (mlx-core sweep): the TU carries MLX's own bf16_math.h, which defines these bfloat
// overloads itself - suppress the shim's to keep one definition.
#ifdef M2V_MLX_TREE
#define M2V_SIMD_RED_BF(NAME, BUILTIN)
#else
#define M2V_SIMD_RED_BF(NAME, BUILTIN) METAL_FUNC bfloat NAME(bfloat x) { return bfloat(BUILTIN((float)x)); }
#endif
// A third argument stands before the loop over a vector's elements.
#define M2V_SIMD_RED(NAME, BUILTIN, ...)                                                                               \
  template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> NAME(T x) {                                      \
    static_assert(sizeof(T) <= 4, "simd reductions and scans on 64-bit types are not supported: the value would be truncated to 32 bits"); \
    using W = conditional_t<__is_integral(T), conditional_t<__is_signed(T), int, uint>, float>;                        \
    return (T)BUILTIN((W)x);                                                                                            \
  }                                                                                                                    \
  M2V_SIMD_RED_BF(NAME, BUILTIN)                                                                                       \
  template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V) && !is_same_v<V, bfloat>, V> NAME(V x) {            \
    V r;                                                                                                               \
    __VA_ARGS__                                                                                                        \
    for (int i = 0; i < m2v_count<V>::value; i++) r[i] = NAME(x[i]);                                                   \
    return r;                                                                                                          \
  }
M2V_SIMD_RED(simd_sum, sub_group_reduce_add)
M2V_SIMD_RED(simd_max, sub_group_reduce_max)
M2V_SIMD_RED(simd_min, sub_group_reduce_min)
// ---- the lanes that run, for the operations clspv has no subgroup instruction for ----
// Bit i % 32 of word i / 32 is lane i. A lane that has returned, or that is on the other side of a branch, has no bit. Metal skips such a
// lane, and SPIR-V leaves a shuffle that reads it undefined, so the operations below ask before they read. Two words, as in simd_ballot.
METAL_FUNC uint2 m2v_running() { return sub_group_ballot(1).xy; }
METAL_FUNC bool m2v_runs(uint2 run, uint l) { return (((l < 32u ? run.x : run.y) >> (l & 31u)) & 1u) != 0u; }
METAL_FUNC bool m2v_all_run(uint2 run) { return ::popcount(run.x) + ::popcount(run.y) == (uint)get_sub_group_size(); }
// The product over the lanes that run. When all of them do, every lane folds in the lane whose index differs in one bit, bit by bit.
// Otherwise each running lane is read in turn: every lane sees the same ballot, so all of them take the same way.
template <typename T> METAL_FUNC T m2v_simd_product(T x) {
  const uint2 run = m2v_running();
  const uint n = get_sub_group_size();
  T r = T(1);
  if (m2v_all_run(run)) {
    r = x;
    for (uint o = n >> 1; o; o >>= 1) r *= m2v_shuffle_xor(r, o);
  } else {
    for (uint i = 0u; i < n; i++)
      if (m2v_runs(run, i)) r *= m2v_shuffle(x, i);
  }
  return r;
}
// The product over the running lanes below this one, and with OWN over this one too: Hillis-Steele when all lanes run.
template <bool OWN, typename T> METAL_FUNC T m2v_simd_prefix_product(T x) {
  const uint2 run = m2v_running();
  const uint n = get_sub_group_size(), l = get_sub_group_local_id();
  T r = T(1);
  if (m2v_all_run(run)) {
    for (uint o = 1u; o < n; o <<= 1) {
      const T y = m2v_shuffle(x, l >= o ? l - o : l);
      if (l >= o) x *= y;
    }
    if (OWN) {
      r = x;
    } else {
      const T y = m2v_shuffle(x, l ? l - 1u : l);
      if (l) r = y;
    }
  } else {
    for (uint i = 0u; i < n; i++) {
      if (m2v_runs(run, i)) {
        const T y = m2v_shuffle(x, i);
        if (OWN ? i <= l : i < l) r *= y;
      }
    }
  }
  return r;
}
#ifdef M2V_NATIVE_INTEGER_SUBGROUP_PRODUCTS
// The patched producer consumes these convergent calls on devices with
// VK_SUBGROUP_FEATURE_ARITHMETIC_BIT. Multiplication wraps modulo 2^32;
// leave floating-point, bfloat and non-32-bit overloads on the portable path.
#define M2V_INTEGER_PRODUCT(NAME, SYMBOL)                                                                             \
  extern "C" uint SYMBOL(uint) __attribute__((convergent, const));                                                      \
  METAL_FUNC uint NAME(uint x) { return SYMBOL(x); }                                                                   \
  METAL_FUNC int NAME(int x) { return as_type<int>(SYMBOL(as_type<uint>(x))); }
M2V_INTEGER_PRODUCT(simd_product, m2v_subgroup_product_u32)
M2V_INTEGER_PRODUCT(simd_prefix_inclusive_product, m2v_subgroup_product_inclusive_u32)
M2V_INTEGER_PRODUCT(simd_prefix_exclusive_product, m2v_subgroup_product_exclusive_u32)
#undef M2V_INTEGER_PRODUCT
#endif
// Too long to be unrolled unasked, and clspv cannot index a private bfloat vector by a variable.
M2V_SIMD_RED(simd_product, m2v_simd_product, _Pragma("clang loop unroll(full)"))
M2V_SIMD_RED(simd_prefix_inclusive_product, m2v_simd_prefix_product<true>, _Pragma("clang loop unroll(full)"))
M2V_SIMD_RED(simd_prefix_exclusive_product, m2v_simd_prefix_product<false>, _Pragma("clang loop unroll(full)"))
M2V_SIMD_RED(simd_prefix_inclusive_sum, sub_group_scan_inclusive_add)
M2V_SIMD_RED(simd_prefix_exclusive_sum, sub_group_scan_exclusive_add)

// ---- the shifts that go on in a second value: simd_shuffle_and_fill_up and _down ----
// Each block of `m` lanes shifts by `d`. Metal: where the shift reads past the edge of the block, it goes on in the filling from the other
// edge. Up by 1, the first lane gets the filling of the last one, not its own. So every lane reads the lane a rotation reads, and a lane
// whose reader is past the edge hands out its filling instead of its value.
// The lane at the other edge may not run (the last simdgroup of a dispatch can be short of lanes). The reader then keeps its own filling,
// which is the same value whenever the filling is the same in all lanes.
template <typename T> METAL_FUNC T m2v_fill_up(T x, T f, uint d, uint m) {
  const uint2 run = m2v_running();
  const uint l = get_sub_group_local_id(), at = l % m, by = d % m;
  const uint from = at >= by ? l - by : l - by + m;
  const bool reads = at >= d || m2v_runs(run, from);
  const T y = m2v_shuffle(at + d < m ? x : f, reads ? from : l);
  return reads ? y : f;
}
template <typename T> METAL_FUNC T m2v_fill_down(T x, T f, uint d, uint m) {
  const uint2 run = m2v_running();
  const uint l = get_sub_group_local_id(), at = l % m, by = d % m;
  const uint from = at + by < m ? l + by : l + by - m;
  const bool reads = at + d < m || m2v_runs(run, from);
  const T y = m2v_shuffle(at >= d ? x : f, reads ? from : l);
  return reads ? y : f;
}

// ---- simd_and, simd_or, simd_xor ----
// clspv has no bitwise subgroup reduction, and a butterfly of shuffles would read lanes that are inactive, which Metal skips. An
// addition skips them too. Each of the 8 sums takes one bit of every byte: a byte holds the count of up to 128 lanes without a
// carry into the next, so it is not 0 when any lane has the bit, and odd when an odd number of lanes has it.
template <bool XOR> METAL_FUNC uint m2v_simd_bits(uint x) {
  uint r = 0u;
  for (uint i = 0u; i < 8u; i++) {
    const uint n = sub_group_reduce_add((x >> i) & 0x01010101u);
    r |= (XOR ? n & 0x01010101u : ((n + 0x7F7F7F7Fu) >> 7) & 0x01010101u) << i;
  }
  return r;
}
#define M2V_SIMD_BITS(NAME, WORD)                                                                                      \
  template <typename T> METAL_FUNC enable_if_t<__is_integral(T), T> NAME(T v) {                                        \
    static_assert(sizeof(T) <= 4, "simd_and, simd_or and simd_xor on 64-bit types are not supported");                 \
    const uint x = (uint)v;                                                                                            \
    return (T)(WORD);                                                                                                  \
  }                                                                                                                    \
  template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> NAME(V v) {                                     \
    V r;                                                                                                               \
    for (int i = 0; i < m2v_count<V>::value; i++) r[i] = NAME(v[i]);                                                   \
    return r;                                                                                                          \
  }
M2V_SIMD_BITS(simd_or, m2v_simd_bits<false>(x))
M2V_SIMD_BITS(simd_and, ~m2v_simd_bits<false>(~x))
M2V_SIMD_BITS(simd_xor, m2v_simd_bits<true>(x))
// The same on the bits of any type of 1, 2, 4 or 8 bytes: MLX's bf16_math.h takes the exclusive or of floats and of 64-bit integers.
template <typename T> METAL_FUNC T m2v_simd_xor_bits(T x) {
  if constexpr (sizeof(T) == 8) {
    const uint2 v = as_type<uint2>(x);
    return as_type<T>((uint2){m2v_simd_bits<true>(v.x), m2v_simd_bits<true>(v.y)});
  } else {
    using I = conditional_t<sizeof(T) == 1, uchar, conditional_t<sizeof(T) == 2, ushort, uint>>;
    return as_type<T>((I)m2v_simd_bits<true>((uint)as_type<I>(x)));
  }
}

// ---- simd votes: the subgroup vote and ballot instructions (OpGroupNonUniformAny/All/Elect/Ballot) ----
// Bit i of a vote is thread i of the simdgroup. A Vulkan ballot is four 32-bit words; Metal's is 64 bits wide.
class simd_vote {
public:
  typedef ulong vote_t;
  explicit constexpr simd_vote(vote_t v = 0) : m2v_v(v) {}
  explicit constexpr operator vote_t() const { return m2v_v; }
  // true when every thread of the simdgroup voted true: an inactive thread makes it false, unlike simd_all
  bool all() const {
    const uint n = get_max_sub_group_size();
    return m2v_v == (n >= 64u ? ~(vote_t)0 : ((vote_t)1 << n) - 1);
  }
  bool any() const { return m2v_v != 0; }

private:
  vote_t m2v_v;
};
METAL_FUNC bool simd_any(bool expr) { return sub_group_any(expr ? 1 : 0) != 0; }
METAL_FUNC bool simd_all(bool expr) { return sub_group_all(expr ? 1 : 0) != 0; }
METAL_FUNC bool simd_is_first() { return sub_group_elect() != 0; }
METAL_FUNC simd_vote simd_ballot(bool expr) {
  const uint4 b = sub_group_ballot(expr ? 1 : 0);
  return simd_vote((simd_vote::vote_t)b.x | ((simd_vote::vote_t)b.y << 32));
}
METAL_FUNC simd_vote simd_active_threads_mask() { return simd_ballot(true); }

// ---- quad (4-lane) operations ----
// A quad is the four lanes whose index differs in its two low bits. Each lane first folds in its neighbour, then the other pair by a lane
// of it that runs: after the first step both lanes of a pair hold the pair's result. A lane that does not run is neither read nor counted.
struct m2v_op_add { template <typename T> static METAL_FUNC T of(T a, T b) { return (T)(a + b); } };
struct m2v_op_max { template <typename T> static METAL_FUNC T of(T a, T b) { return max(a, b); } };
struct m2v_op_min { template <typename T> static METAL_FUNC T of(T a, T b) { return min(a, b); } };
template <typename OP, typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> m2v_quad_fold(T x, uint l, uint near, uint far) {
  const T a = m2v_shuffle(x, near);
  if (near != l) x = OP::of(x, a);
  const T b = m2v_shuffle(x, far);
  if (far != l) x = OP::of(x, b);
  return x;
}
template <typename OP, typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> m2v_quad_fold(V x, uint l, uint near, uint far) {
  V r;
  // the loop must not survive, as in the products above
#pragma clang loop unroll(full)
  for (int i = 0; i < m2v_count<V>::value; i++) r[i] = m2v_quad_fold<OP>(x[i], l, near, far);
  return r;
}
template <typename OP, typename T> METAL_FUNC T m2v_quad(T x) {
  const uint2 run = m2v_running();
  const uint l = get_sub_group_local_id();
  const uint near = m2v_runs(run, l ^ 1u) ? l ^ 1u : l;
  const uint far = m2v_runs(run, l ^ 2u) ? l ^ 2u : m2v_runs(run, l ^ 3u) ? l ^ 3u : l;
  return m2v_quad_fold<OP>(x, l, near, far);
}
template <typename T> METAL_FUNC T quad_sum(T x) { return m2v_quad<m2v_op_add>(x); }
template <typename T> METAL_FUNC T quad_max(T x) { return m2v_quad<m2v_op_max>(x); }
template <typename T> METAL_FUNC T quad_min(T x) { return m2v_quad<m2v_op_min>(x); }

// ---- simdgroup_load / simdgroup_store (Metal 3): the Apple 8x8 fragment layout over any device or threadgroup pointer ----
template <typename T, typename P> METAL_FUNC void simdgroup_load(simdgroup_matrix<T, 8, 8>& dst, P src, size_t ld) {
  const uint lane = get_sub_group_local_id();
  const int r = m2v_row(lane), c = m2v_col(lane);
  dst.el[0] = T(src[(size_t)r * ld + c]);
  dst.el[1] = T(src[(size_t)r * ld + c + 1]);
}
// origin is (column, row) offsets in elements; transpose loads the transposed tile (dst(r, c) = src(c, r)).
template <typename T, typename P>
METAL_FUNC void simdgroup_load(simdgroup_matrix<T, 8, 8>& dst, P src, size_t ld, ulong2 origin, bool transpose) {
  const uint lane = get_sub_group_local_id();
  const int r = m2v_row(lane), c = m2v_col(lane);
  if (transpose) {
    dst.el[0] = T(src[(origin.y + c) * ld + origin.x + r]);
    dst.el[1] = T(src[(origin.y + c + 1) * ld + origin.x + r]);
  } else {
    dst.el[0] = T(src[(origin.y + r) * ld + origin.x + c]);
    dst.el[1] = T(src[(origin.y + r) * ld + origin.x + c + 1]);
  }
}
template <typename T, typename P> METAL_FUNC void simdgroup_store(const simdgroup_matrix<T, 8, 8>& src, P dst, size_t ld) {
  const uint lane = get_sub_group_local_id();
  const int r = m2v_row(lane), c = m2v_col(lane);
  dst[(size_t)r * ld + c] = src.el[0];
  dst[(size_t)r * ld + c + 1] = src.el[1];
}
template <typename T, typename P>
METAL_FUNC void simdgroup_store(const simdgroup_matrix<T, 8, 8>& src, P dst, size_t ld, ulong2 origin, bool transpose) {
  const uint lane = get_sub_group_local_id();
  const int r = m2v_row(lane), c = m2v_col(lane);
  if (transpose) {
    dst[(origin.y + c) * ld + origin.x + r] = src.el[0];
    dst[(origin.y + c + 1) * ld + origin.x + r] = src.el[1];
  } else {
    dst[(origin.y + r) * ld + origin.x + c] = src.el[0];
    dst[(origin.y + r) * ld + origin.x + c + 1] = src.el[1];
  }
}

// ---- fast:: and precise:: math on vectors ----
#define M2V_FAST_VEC(NAME, SCALAR)                                                                                     \
  namespace fast {                                                                                                     \
  template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> NAME(V x) {                                     \
    V r;                                                                                                               \
    for (int i = 0; i < (int)__builtin_vectorelements(V); i++) r[i] = SCALAR(x[i]);                                    \
    return r;                                                                                                          \
  }                                                                                                                    \
  }
M2V_FAST_VEC(exp, native_exp)
M2V_FAST_VEC(exp2, native_exp2)
M2V_FAST_VEC(log, native_log)
M2V_FAST_VEC(log2, native_log2)
M2V_FAST_VEC(sqrt, native_sqrt)
M2V_FAST_VEC(rsqrt, native_rsqrt)
M2V_FAST_VEC(tanh, ::tanh)
M2V_FAST_VEC(sin, native_sin)
M2V_FAST_VEC(cos, native_cos)

#ifdef M2V_BFLOAT_STRUCT
// ---- bfloat vectors (storage + conversion; arithmetic goes through float) ----
// Fields are raw i16 at the IR level (see the vec_sel<bfloat, N> note in metal_stdlib); the element interface keeps
// bfloat semantics with round-to-nearest-even narrowing on every write.
#define M2V_BFVEC_COMMON(NAME, N)                                                                                      \
  static constexpr int m2v_n = N;                                                                                      \
  METAL_FUNC NAME() = default;                                                                                         \
  METAL_FUNC bfloat operator[](int i) const { bfloat r; r.bits = (&x)[i]; return r; }                                  \
  struct ref {                                                                                                         \
    ushort* slot;                                                                                                      \
    ushort bits;                                                                                                       \
    METAL_FUNC ref(ushort* s, ushort b) : slot(s), bits(b) {}                                                          \
    METAL_FUNC ref(float f) : slot(nullptr), bits(bfloat(f).bits) {}                                                   \
    METAL_FUNC operator bfloat() const { bfloat r; r.bits = slot ? *slot : bits; return r; }                           \
    METAL_FUNC operator float() const { return as_float((uint)(slot ? *slot : bits) << 16); }                          \
    METAL_FUNC ref& operator=(bfloat b) { if (slot) *slot = b.bits; else bits = b.bits; return *this; }                \
    METAL_FUNC ref& operator=(float f) { return *this = bfloat(f); }                                                   \
  };                                                                                                                   \
  METAL_FUNC ref operator[](int i) { return ref{&x + i, 0}; }                                                             \
  template <typename E> METAL_FUNC NAME(E v) { for (int i = 0; i < N; i++) (&x)[i] = bfloat((float)v[i]).bits; }
struct bfloat2 { ushort x, y;
  M2V_BFVEC_COMMON(bfloat2, 2)
  METAL_FUNC bfloat2(bfloat a, bfloat b) : x(a.bits), y(b.bits) {} };
struct bfloat3 { ushort x, y, z, m2v_pad;  // 8 bytes, as every three-element vector has the size of a four-element one
  M2V_BFVEC_COMMON(bfloat3, 3)
  METAL_FUNC bfloat3(bfloat a, bfloat b, bfloat c) : x(a.bits), y(b.bits), z(c.bits) {} };
struct bfloat4 { ushort x, y, z, w;
  M2V_BFVEC_COMMON(bfloat4, 4)
  METAL_FUNC bfloat4(bfloat a, bfloat b, bfloat c, bfloat d) : x(a.bits), y(b.bits), z(c.bits), w(d.bits) {} };

// ---- metal::array ----
template <typename T, size_t N> struct array {
  T _data[N];
  METAL_FUNC constexpr size_t size() const { return N; }
  METAL_FUNC T& operator[](size_t i) { return _data[i]; }
  METAL_FUNC const T& operator[](size_t i) const { return _data[i]; }
  METAL_FUNC T* data() { return _data; }
};

// ---- Apple built-ins that standard-library headers wrap (glm_glue.metal re-declares bfloat math through them) ----
#define __METAL_MAYBE_FAST_MATH__ 0
#define __METAL_FAST_MATH__ 0
#define __METAL_PRECISE_MATH__ 0
#define M2V_BUILTIN1(N, F) template <typename T> METAL_FUNC T __metal_##N(T x, int) { return F(x); }
M2V_BUILTIN1(fabs, ::fabs) M2V_BUILTIN1(exp, ::exp) M2V_BUILTIN1(exp2, ::exp2) M2V_BUILTIN1(log, ::log) M2V_BUILTIN1(log2, ::log2)
M2V_BUILTIN1(sqrt, ::sqrt) M2V_BUILTIN1(rsqrt, ::rsqrt) M2V_BUILTIN1(tanh, ::tanh) M2V_BUILTIN1(sin, ::sin) M2V_BUILTIN1(cos, ::cos)

// ---- The rest of Apple's internals MLX's bf16_math.h and steel nax.h call: the trailing int is Metal's
// fast-math flag (one precision here) and arity follows the internal spellings. The simd forms the OpenCL
// headers lack are the shim's own above, which skip the lanes that do not run.
#define M2V_BUILTIN2(N, F) template <typename T> METAL_FUNC T __metal_##N(T x, T y, int) { return F(x, y); }
M2V_BUILTIN1(acos, ::acos) M2V_BUILTIN1(acosh, ::acosh) M2V_BUILTIN1(asin, ::asin) M2V_BUILTIN1(asinh, ::asinh)
M2V_BUILTIN1(atan, ::atan) M2V_BUILTIN1(atanh, ::atanh) M2V_BUILTIN1(ceil, ::ceil) M2V_BUILTIN1(cosh, ::cosh) M2V_BUILTIN1(sinh, ::sinh) M2V_BUILTIN1(tan, ::tan)
M2V_BUILTIN1(exp10, ::exp10) M2V_BUILTIN1(floor, ::floor) M2V_BUILTIN1(log10, ::log10) M2V_BUILTIN1(rint, ::rint)
M2V_BUILTIN1(round, ::round) M2V_BUILTIN1(trunc, ::trunc) M2V_BUILTIN1(cospi, ::cospi) M2V_BUILTIN1(sinpi, ::sinpi)
M2V_BUILTIN1(tanpi, ::tanpi) M2V_BUILTIN2(atan2, ::atan2) M2V_BUILTIN2(fmax, ::fmax) M2V_BUILTIN2(fmin, ::fmin)
M2V_BUILTIN2(fmod, ::fmod) M2V_BUILTIN2(pow, ::pow) M2V_BUILTIN2(powr, ::powr)
template <typename T> METAL_FUNC T __metal_fract(T x, int) { T ip; return ::fract(x, &ip); }
template <typename T> METAL_FUNC T __metal_fma(T x, T y, T z) { return ::fma(x, y, z); }
template <typename T> METAL_FUNC T __metal_nextafter(T x, T y) { return ::nextafter(x, y); }
template <typename T> METAL_FUNC T __metal_divide(T x, T y, int) { return x / y; }
template <typename T> METAL_FUNC T __metal_ldexp(T x, int k, int) { return ::ldexp(x, k); }
template <typename T, typename E> METAL_FUNC T __metal_frexp(T x, E* e) { return ::frexp(x, e); }
template <typename T> METAL_FUNC T __metal_fmax3(T x, T y, T z, int) { return ::fmax(::fmax(x, y), z); }
template <typename T> METAL_FUNC T __metal_fmin3(T x, T y, T z, int) { return ::fmin(::fmin(x, y), z); }
template <typename T> METAL_FUNC T __metal_fmedian3(T x, T y, T z, int) { return __metal_fmax(__metal_fmin(x, y, 0), __metal_fmin(__metal_fmax(x, y, 0), z, 0), 0); }
METAL_FUNC uint __metal_get_thread_index_in_simdgroup() { return get_sub_group_local_id(); }
// The argument is a type tag: the result has its type (MLX's steel NAX headers pass ushort()).
METAL_FUNC ushort __metal_get_thread_index_in_simdgroup(ushort) { return (ushort)get_sub_group_local_id(); }
METAL_FUNC uint __metal_get_thread_index_in_simdgroup(uint) { return get_sub_group_local_id(); }
METAL_FUNC uint __metal_get_simdgroup_size(ushort) { return get_sub_group_size(); }
template <typename T> METAL_FUNC T __metal_simd_broadcast(T x, ushort l) { return simd_broadcast(x, l); }
template <typename T> METAL_FUNC T __metal_simd_shuffle(T x, ushort l) { return simd_shuffle(x, l); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_xor(T x, ushort m) { return simd_shuffle_xor(x, m); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_up(T x, ushort d) { return simd_shuffle_up(x, d); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_down(T x, ushort d) { return simd_shuffle_down(x, d); }
template <typename T> METAL_FUNC T __metal_simd_sum(T x) { return simd_sum(x); }
template <typename T> METAL_FUNC T __metal_simd_max(T x) { return simd_max(x); }
template <typename T> METAL_FUNC T __metal_simd_min(T x) { return simd_min(x); }
template <typename T> METAL_FUNC T __metal_simd_prefix_inclusive_sum(T x) { return simd_prefix_inclusive_sum(x); }
template <typename T> METAL_FUNC T __metal_simd_prefix_exclusive_sum(T x) { return simd_prefix_exclusive_sum(x); }
template <typename T> METAL_FUNC T __metal_simd_product(T x) { return m2v_simd_product(x); }
template <typename T> METAL_FUNC T __metal_simd_xor(T x) { return m2v_simd_xor_bits(x); }
template <typename T> METAL_FUNC T __metal_simd_prefix_inclusive_product(T x) { return m2v_simd_prefix_product<true>(x); }
template <typename T> METAL_FUNC T __metal_simd_prefix_exclusive_product(T x) { return m2v_simd_prefix_product<false>(x); }
// ---- simd_shuffle_and_fill / rotate: no OpenCL builtin; exact for a power-of-two simdgroup over sub_group_shuffle.
// Metal: fill goes on in `filling` from the other block edge (m2v_fill_up, m2v_fill_down); rotate wraps around. Every lane takes part
// in the shuffle, and a lane without a source reads itself: under `in ? shuffle(x, l - d) : f` lane l - d can be on the other side
// of the branch, and SPIR-V leaves a shuffle from an inactive lane undefined. The prefix products above do the same, and as there the
// loop over the elements of a vector must not survive.
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_and_fill_up(T x, T f, ushort d, ushort m) { return m2v_fill_up(x, f, d, m); }
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_and_fill_up(T x, T f, ushort d) { return simd_shuffle_and_fill_up(x, f, d, (ushort)get_sub_group_size()); }
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_and_fill_down(T x, T f, ushort d, ushort m) { return m2v_fill_down(x, f, d, m); }
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_and_fill_down(T x, T f, ushort d) { return simd_shuffle_and_fill_down(x, f, d, (ushort)get_sub_group_size()); }
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_rotate_up(T x, ushort d, ushort m) { const uint l = get_sub_group_local_id(); return m2v_shuffle(x, (l % m) >= d ? l - d : l - d + m); }
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_rotate_up(T x, ushort d) { return simd_shuffle_rotate_up(x, d, (ushort)get_sub_group_size()); }
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_rotate_down(T x, ushort d, ushort m) { const uint l = get_sub_group_local_id(); return m2v_shuffle(x, (l % m) + d < m ? l + d : l + d - m); }
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_rotate_down(T x, ushort d) { return simd_shuffle_rotate_down(x, d, (ushort)get_sub_group_size()); }
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_and_fill_up(V x, V f, ushort d, ushort m) { V r; _Pragma("clang loop unroll(full)") for (int i = 0; i < m2v_count<V>::value; i++) r[i] = simd_shuffle_and_fill_up(x[i], f[i], d, m); return r; }
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_and_fill_up(V x, V f, ushort d) { return simd_shuffle_and_fill_up(x, f, d, (ushort)get_sub_group_size()); }
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_and_fill_down(V x, V f, ushort d, ushort m) { V r; _Pragma("clang loop unroll(full)") for (int i = 0; i < m2v_count<V>::value; i++) r[i] = simd_shuffle_and_fill_down(x[i], f[i], d, m); return r; }
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_and_fill_down(V x, V f, ushort d) { return simd_shuffle_and_fill_down(x, f, d, (ushort)get_sub_group_size()); }
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_rotate_up(V x, ushort d, ushort m) { V r; for (int i = 0; i < m2v_count<V>::value; i++) r[i] = simd_shuffle_rotate_up(x[i], d, m); return r; }
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_rotate_up(V x, ushort d) { return simd_shuffle_rotate_up(x, d, (ushort)get_sub_group_size()); }
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_rotate_down(V x, ushort d, ushort m) { V r; for (int i = 0; i < m2v_count<V>::value; i++) r[i] = simd_shuffle_rotate_down(x[i], d, m); return r; }
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_rotate_down(V x, ushort d) { return simd_shuffle_rotate_down(x, d, (ushort)get_sub_group_size()); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_and_fill_up(T x, T f, ushort d, ushort m) { return simd_shuffle_and_fill_up(x, f, d, m); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_and_fill_up(T x, T f, ushort d) { return simd_shuffle_and_fill_up(x, f, d); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_and_fill_down(T x, T f, ushort d, ushort m) { return simd_shuffle_and_fill_down(x, f, d, m); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_and_fill_down(T x, T f, ushort d) { return simd_shuffle_and_fill_down(x, f, d); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_rotate_up(T x, ushort d, ushort m) { return simd_shuffle_rotate_up(x, d, m); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_rotate_up(T x, ushort d) { return simd_shuffle_rotate_up(x, d); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_rotate_down(T x, ushort d, ushort m) { return simd_shuffle_rotate_down(x, d, m); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_rotate_down(T x, ushort d) { return simd_shuffle_rotate_down(x, d); }

} // namespace metal

#else
// ---- bfloat vectors (storage + conversion; arithmetic goes through float) ----
#define M2V_BFVEC_COMMON(NAME, N)                                                                                      \
  static constexpr int m2v_n = N;                                                                                      \
  METAL_FUNC NAME() = default;                                                                                         \
  METAL_FUNC bfloat& operator[](int i) { return (&x)[i]; }                                                             \
  METAL_FUNC const bfloat& operator[](int i) const { return (&x)[i]; }                                                 \
  /* one scalar fills every element (bfloat4(bfloat(0.0f)), bfloat4(0.0f)); a vector converts element by element */    \
  template <typename S, enable_if_t<__is_arithmetic(S), int> = 0> METAL_FUNC NAME(S s) {                               \
    const bfloat b = m2v_to_bfloat(s);                                                                                 \
    for (int i = 0; i < N; i++) (&x)[i] = b;                                                                           \
  }                                                                                                                    \
  template <typename E, enable_if_t<!__is_arithmetic(E), int> = 0> METAL_FUNC NAME(E v) {                              \
    for (int i = 0; i < N; i++) (&x)[i] = bfloat((float)v[i]);                                                         \
  }
struct bfloat2 { bfloat x, y;
  M2V_BFVEC_COMMON(bfloat2, 2)
  METAL_FUNC bfloat2(bfloat a, bfloat b) : x(a), y(b) {} };
struct bfloat3 { bfloat x, y, z, m2v_pad;  // 8 bytes, as every three-element vector has the size of a four-element one
  M2V_BFVEC_COMMON(bfloat3, 3)
  METAL_FUNC bfloat3(bfloat a, bfloat b, bfloat c) : x(a), y(b), z(c) {} };
struct bfloat4 { bfloat x, y, z, w;
  M2V_BFVEC_COMMON(bfloat4, 4)
  METAL_FUNC bfloat4(bfloat a, bfloat b, bfloat c, bfloat d) : x(a), y(b), z(c), w(d) {} };
static_assert(sizeof(bfloat2) == 4 && sizeof(bfloat3) == 8 && sizeof(bfloat4) == 8, "bfloat vectors have the sizes of the half ones");

// ---- store_hadamard_vector: keep uzu's helper callable when the source vector type must be deduced ----
// uzu writes the source parameter as `vec<SourceT, 4>`. The shim spells vec<T, N> through vec_sel<...>::type, which is
// a non-deduced context, so template argument deduction cannot recover SourceT from a builtin vector argument and the
// helper is discarded as a candidate. Take the source under its own deduced type and keep uzu's write: convert to the
// destination element type, then store through the packed reinterpret.
template <typename T, typename E>
METAL_FUNC void store_hadamard_vector(device T* destination, const E source) {
  *reinterpret_cast<device packed_vec<T, 4>*>(destination) = vec<T, 4>(source);
}


// ---- bfloat compound assignments (struct fallback only: on the __bf16 typedef the native operators already have
// Metal's widen-operate-narrow semantics, and free overloads on a builtin type are ill-formed) ----
#ifdef M2V_BFLOAT_STRUCT
METAL_FUNC bfloat& operator+=(bfloat& a, const bfloat& b) { a = bfloat(float(a) + float(b)); return a; }
METAL_FUNC bfloat& operator-=(bfloat& a, const bfloat& b) { a = bfloat(float(a) - float(b)); return a; }
METAL_FUNC bfloat& operator*=(bfloat& a, const bfloat& b) { a = bfloat(float(a) * float(b)); return a; }
METAL_FUNC bfloat& operator/=(bfloat& a, const bfloat& b) { a = bfloat(float(a) / float(b)); return a; }
#endif

// ---- metal::array ----
template <typename T, size_t N> struct array {
  T _data[N];
  METAL_FUNC constexpr size_t size() const { return N; }
  METAL_FUNC T& operator[](size_t i) { return _data[i]; }
  METAL_FUNC const T& operator[](size_t i) const { return _data[i]; }
  METAL_FUNC T* data() { return _data; }
};

// ---- Apple built-ins that standard-library headers wrap (glm_glue.metal re-declares bfloat math through them) ----
#define __METAL_MAYBE_FAST_MATH__ 0
#define __METAL_FAST_MATH__ 0
#define __METAL_PRECISE_MATH__ 0
#define M2V_BUILTIN1(N, F) template <typename T> METAL_FUNC T __metal_##N(T x, int) { return F(x); }
M2V_BUILTIN1(fabs, ::fabs) M2V_BUILTIN1(exp, ::exp) M2V_BUILTIN1(exp2, ::exp2) M2V_BUILTIN1(log, ::log) M2V_BUILTIN1(log2, ::log2)
M2V_BUILTIN1(sqrt, ::sqrt) M2V_BUILTIN1(rsqrt, ::rsqrt) M2V_BUILTIN1(tanh, ::tanh) M2V_BUILTIN1(sin, ::sin) M2V_BUILTIN1(cos, ::cos)

// ---- The rest of Apple's internals MLX's bf16_math.h and steel nax.h call: the trailing int is Metal's
// fast-math flag (one precision here) and arity follows the internal spellings. The simd forms the OpenCL
// headers lack are the shim's own above, which skip the lanes that do not run.
#define M2V_BUILTIN2(N, F) template <typename T> METAL_FUNC T __metal_##N(T x, T y, int) { return F(x, y); }
M2V_BUILTIN1(acos, ::acos) M2V_BUILTIN1(acosh, ::acosh) M2V_BUILTIN1(asin, ::asin) M2V_BUILTIN1(asinh, ::asinh)
M2V_BUILTIN1(atan, ::atan) M2V_BUILTIN1(atanh, ::atanh) M2V_BUILTIN1(ceil, ::ceil) M2V_BUILTIN1(cosh, ::cosh) M2V_BUILTIN1(sinh, ::sinh) M2V_BUILTIN1(tan, ::tan)
M2V_BUILTIN1(exp10, ::exp10) M2V_BUILTIN1(floor, ::floor) M2V_BUILTIN1(log10, ::log10) M2V_BUILTIN1(rint, ::rint)
M2V_BUILTIN1(round, ::round) M2V_BUILTIN1(trunc, ::trunc) M2V_BUILTIN1(cospi, ::cospi) M2V_BUILTIN1(sinpi, ::sinpi)
M2V_BUILTIN1(tanpi, ::tanpi) M2V_BUILTIN2(atan2, ::atan2) M2V_BUILTIN2(fmax, ::fmax) M2V_BUILTIN2(fmin, ::fmin)
M2V_BUILTIN2(fmod, ::fmod) M2V_BUILTIN2(pow, ::pow) M2V_BUILTIN2(powr, ::powr)
template <typename T> METAL_FUNC T __metal_fract(T x, int) { T ip; return ::fract(x, &ip); }
template <typename T> METAL_FUNC T __metal_fma(T x, T y, T z) { return ::fma(x, y, z); }
template <typename T> METAL_FUNC T __metal_nextafter(T x, T y) { return ::nextafter(x, y); }
template <typename T> METAL_FUNC T __metal_divide(T x, T y, int) { return x / y; }
template <typename T> METAL_FUNC T __metal_ldexp(T x, int k, int) { return ::ldexp(x, k); }
template <typename T, typename E> METAL_FUNC T __metal_frexp(T x, E* e) { return ::frexp(x, e); }
template <typename T> METAL_FUNC T __metal_fmax3(T x, T y, T z, int) { return ::fmax(::fmax(x, y), z); }
template <typename T> METAL_FUNC T __metal_fmin3(T x, T y, T z, int) { return ::fmin(::fmin(x, y), z); }
template <typename T> METAL_FUNC T __metal_fmedian3(T x, T y, T z, int) { return __metal_fmax(__metal_fmin(x, y, 0), __metal_fmin(__metal_fmax(x, y, 0), z, 0), 0); }
METAL_FUNC uint __metal_get_thread_index_in_simdgroup() { return get_sub_group_local_id(); }
// The argument is a type tag: the result has its type (MLX's steel NAX headers pass ushort()).
METAL_FUNC ushort __metal_get_thread_index_in_simdgroup(ushort) { return (ushort)get_sub_group_local_id(); }
METAL_FUNC uint __metal_get_thread_index_in_simdgroup(uint) { return get_sub_group_local_id(); }
METAL_FUNC uint __metal_get_simdgroup_size(ushort) { return get_sub_group_size(); }
template <typename T> METAL_FUNC T __metal_simd_broadcast(T x, ushort l) { return simd_broadcast(x, l); }
template <typename T> METAL_FUNC T __metal_simd_shuffle(T x, ushort l) { return simd_shuffle(x, l); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_xor(T x, ushort m) { return simd_shuffle_xor(x, m); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_up(T x, ushort d) { return simd_shuffle_up(x, d); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_down(T x, ushort d) { return simd_shuffle_down(x, d); }
template <typename T> METAL_FUNC T __metal_simd_sum(T x) { return simd_sum(x); }
template <typename T> METAL_FUNC T __metal_simd_max(T x) { return simd_max(x); }
template <typename T> METAL_FUNC T __metal_simd_min(T x) { return simd_min(x); }
template <typename T> METAL_FUNC T __metal_simd_prefix_inclusive_sum(T x) { return simd_prefix_inclusive_sum(x); }
template <typename T> METAL_FUNC T __metal_simd_prefix_exclusive_sum(T x) { return simd_prefix_exclusive_sum(x); }
template <typename T> METAL_FUNC T __metal_simd_product(T x) { return m2v_simd_product(x); }
template <typename T> METAL_FUNC T __metal_simd_xor(T x) { return m2v_simd_xor_bits(x); }
template <typename T> METAL_FUNC T __metal_simd_prefix_inclusive_product(T x) { return m2v_simd_prefix_product<true>(x); }
template <typename T> METAL_FUNC T __metal_simd_prefix_exclusive_product(T x) { return m2v_simd_prefix_product<false>(x); }
// ---- simd_shuffle_and_fill / rotate: no OpenCL builtin; exact for a power-of-two simdgroup over sub_group_shuffle.
// Metal: fill goes on in `filling` from the other block edge (m2v_fill_up, m2v_fill_down); rotate wraps around. Every lane takes part
// in the shuffle, and a lane without a source reads itself: under `in ? shuffle(x, l - d) : f` lane l - d can be on the other side
// of the branch, and SPIR-V leaves a shuffle from an inactive lane undefined. The prefix products above do the same, and as there the
// loop over the elements of a vector must not survive.
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_and_fill_up(T x, T f, ushort d, ushort m) { return m2v_fill_up(x, f, d, m); }
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_and_fill_up(T x, T f, ushort d) { return simd_shuffle_and_fill_up(x, f, d, (ushort)get_sub_group_size()); }
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_and_fill_down(T x, T f, ushort d, ushort m) { return m2v_fill_down(x, f, d, m); }
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_and_fill_down(T x, T f, ushort d) { return simd_shuffle_and_fill_down(x, f, d, (ushort)get_sub_group_size()); }
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_rotate_up(T x, ushort d, ushort m) { const uint l = get_sub_group_local_id(); return m2v_shuffle(x, (l % m) >= d ? l - d : l - d + m); }
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_rotate_up(T x, ushort d) { return simd_shuffle_rotate_up(x, d, (ushort)get_sub_group_size()); }
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_rotate_down(T x, ushort d, ushort m) { const uint l = get_sub_group_local_id(); return m2v_shuffle(x, (l % m) + d < m ? l + d : l + d - m); }
template <typename T> METAL_FUNC enable_if_t<__is_arithmetic(T), T> simd_shuffle_rotate_down(T x, ushort d) { return simd_shuffle_rotate_down(x, d, (ushort)get_sub_group_size()); }
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_and_fill_up(V x, V f, ushort d, ushort m) { V r; _Pragma("clang loop unroll(full)") for (int i = 0; i < m2v_count<V>::value; i++) r[i] = simd_shuffle_and_fill_up(x[i], f[i], d, m); return r; }
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_and_fill_up(V x, V f, ushort d) { return simd_shuffle_and_fill_up(x, f, d, (ushort)get_sub_group_size()); }
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_and_fill_down(V x, V f, ushort d, ushort m) { V r; _Pragma("clang loop unroll(full)") for (int i = 0; i < m2v_count<V>::value; i++) r[i] = simd_shuffle_and_fill_down(x[i], f[i], d, m); return r; }
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_and_fill_down(V x, V f, ushort d) { return simd_shuffle_and_fill_down(x, f, d, (ushort)get_sub_group_size()); }
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_rotate_up(V x, ushort d, ushort m) { V r; for (int i = 0; i < m2v_count<V>::value; i++) r[i] = simd_shuffle_rotate_up(x[i], d, m); return r; }
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_rotate_up(V x, ushort d) { return simd_shuffle_rotate_up(x, d, (ushort)get_sub_group_size()); }
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_rotate_down(V x, ushort d, ushort m) { V r; for (int i = 0; i < m2v_count<V>::value; i++) r[i] = simd_shuffle_rotate_down(x[i], d, m); return r; }
template <typename V> METAL_FUNC enable_if_t<!__is_arithmetic(V), V> simd_shuffle_rotate_down(V x, ushort d) { return simd_shuffle_rotate_down(x, d, (ushort)get_sub_group_size()); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_and_fill_up(T x, T f, ushort d, ushort m) { return simd_shuffle_and_fill_up(x, f, d, m); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_and_fill_up(T x, T f, ushort d) { return simd_shuffle_and_fill_up(x, f, d); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_and_fill_down(T x, T f, ushort d, ushort m) { return simd_shuffle_and_fill_down(x, f, d, m); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_and_fill_down(T x, T f, ushort d) { return simd_shuffle_and_fill_down(x, f, d); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_rotate_up(T x, ushort d, ushort m) { return simd_shuffle_rotate_up(x, d, m); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_rotate_up(T x, ushort d) { return simd_shuffle_rotate_up(x, d); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_rotate_down(T x, ushort d, ushort m) { return simd_shuffle_rotate_down(x, d, m); }
template <typename T> METAL_FUNC T __metal_simd_shuffle_rotate_down(T x, ushort d) { return simd_shuffle_rotate_down(x, d); }

} // namespace metal

#endif

namespace metal {
// The struct vectors above already have the size and the alignment Metal gives the packed ones, but for the padding of bfloat3.
typedef bfloat2 packed_bfloat2;
typedef packed_vec<bfloat, 3> packed_bfloat3;
typedef bfloat4 packed_bfloat4;
static_assert(sizeof(packed_bfloat2) == 4 && sizeof(packed_bfloat3) == 6 && sizeof(packed_bfloat4) == 8, "a packed vector is its elements");
static_assert(alignof(packed_bfloat2) == 2 && alignof(packed_bfloat3) == 2 && alignof(packed_bfloat4) == 2, "a packed vector is its elements");
} // namespace metal

// packed_* vector constructors
#define packed_char2(...) m2v::mk<packed_char2>(__VA_ARGS__)
#define packed_char4(...) m2v::mk<packed_char4>(__VA_ARGS__)
#define packed_uchar2(...) m2v::mk<packed_uchar2>(__VA_ARGS__)
#define packed_uchar4(...) m2v::mk<packed_uchar4>(__VA_ARGS__)
#define packed_short2(...) m2v::mk<packed_short2>(__VA_ARGS__)
#define packed_short4(...) m2v::mk<packed_short4>(__VA_ARGS__)
#define packed_ushort2(...) m2v::mk<packed_ushort2>(__VA_ARGS__)
#define packed_ushort4(...) m2v::mk<packed_ushort4>(__VA_ARGS__)
#define packed_int2(...) m2v::mk<packed_int2>(__VA_ARGS__)
#define packed_int4(...) m2v::mk<packed_int4>(__VA_ARGS__)
#define packed_uint2(...) m2v::mk<packed_uint2>(__VA_ARGS__)
#define packed_uint4(...) m2v::mk<packed_uint4>(__VA_ARGS__)
#define packed_float2(...) m2v::mk<packed_float2>(__VA_ARGS__)
#define packed_float4(...) m2v::mk<packed_float4>(__VA_ARGS__)
#define packed_half2(...) m2v::mk<packed_half2>(__VA_ARGS__)
#define packed_half4(...) m2v::mk<packed_half4>(__VA_ARGS__)
// three elements: a class, made from the vector (a macro's own name is not expanded again)
#define packed_char3(...) packed_char3(m2v::mk<metal::vec<char, 3>>(__VA_ARGS__))
#define packed_uchar3(...) packed_uchar3(m2v::mk<metal::vec<uchar, 3>>(__VA_ARGS__))
#define packed_short3(...) packed_short3(m2v::mk<metal::vec<short, 3>>(__VA_ARGS__))
#define packed_ushort3(...) packed_ushort3(m2v::mk<metal::vec<ushort, 3>>(__VA_ARGS__))
#define packed_int3(...) packed_int3(m2v::mk<metal::vec<int, 3>>(__VA_ARGS__))
#define packed_uint3(...) packed_uint3(m2v::mk<metal::vec<uint, 3>>(__VA_ARGS__))
#define packed_float3(...) packed_float3(m2v::mk<metal::vec<float, 3>>(__VA_ARGS__))
#define packed_half3(...) packed_half3(m2v::mk<metal::vec<half, 3>>(__VA_ARGS__))
#define packed_bfloat3(...) packed_bfloat3(bfloat3(__VA_ARGS__))

// float2(bfloat2) and friends
namespace m2v {
template <typename V, typename B> METAL_FUNC constexpr metal::enable_if_t<(B::m2v_n > 0), V> mk1(B b) {
  V r;
  for (int i = 0; i < B::m2v_n; i++) r[i] = (elem_t<V>)(float)b[i];
  return r;
}
} // namespace m2v

typedef metal::bfloat bfloat16_t;  // the MLX / Zig-host spelling
typedef half float16_t;

namespace metal {
typedef simdgroup_matrix<half, 8, 8> simdgroup_half8x8;
typedef simdgroup_matrix<float, 8, 8> simdgroup_float8x8;
typedef simdgroup_matrix<bfloat, 8, 8> simdgroup_bfloat8x8;
} // namespace metal
