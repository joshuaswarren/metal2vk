#pragma once
// Metal 4 MetalPerformancePrimitives (mpp::tensor_ops) emulated for Vulkan.
//
// Fragment layout (the one MLX's steel NAX kernels, uzu's MxuFragmentOps<true> and TensorFold's
// flashnext/nemotron kernels all pack for; verified against all four call sites): lane l of a
// 32-lane group holds x = (l & 8) + 4 * (l & 1), y = 4 * ((l >> 4) & 1) + ((l >> 1) & 3); element i
// of a lane's slice of a 16-row tile is at row y + 8 * ((i >> 2) & 1), column x + 4 * (i & 3)
// + 16 * (i >> 3). execution_simdgroups<N> gives each consecutive 32-lane group one of N column
// bands of width COLS / N (the band comes from the threadgroup's subgroup index, which matches how
// kernels pair simdgroups). uzu's MxuStrictFragmentOps and TensorFold's TF_SIMD_FRAGS nax branch
// pack for the other (strict) hardware layout; under this emulation their results land permuted -
// the modules are valid SPIR-V, the numerics are not Apple's.
//
// run() computes each lane's destination elements as an fp32 sum (half/bfloat/4-bit inputs widen
// exactly); cooperative-tensor sources are read with subgroup shuffles, so they are supported at
// execution_simdgroup scope only. A transposed one holds the stored orientation, 16 or 32 rows.
// The relaxed-precision flag is accepted: the emulation always accumulates in fp32.
//
// An int32 destination accumulates in 32-bit integers instead, modulo 2^32: fp32 is exact only up to 2^24.
// As in MPPTensorOpsMatMul2d.h the sources are then both signed or both unsigned: int8 x int8, uint8 x uint8
// or uint8 x uint4b. Every other integer combination is a compile error here, as it is in Metal.
#include "metal_stdlib"

namespace metal {

// ---- scope tags (Apple: these live in metal) ----
struct execution_simdgroup {};
template <int N> struct execution_simdgroups {};

// extents sentinel (metal_tensor): a dimension whose size is known only at run time.
// cholesky_mpp passes int(dynamic_extent) as matmul2d K; that cast is -1, and the
// descriptor packs it as the 12-bit all-ones K field rather than sign-extending.
constexpr unsigned long dynamic_extent = ~0ul;
// The spelling newer kernels pass for the same thing: matmul2d_descriptor(M, N, dynamic_length_v<int>, ...).
template <typename T> constexpr T dynamic_length_v = T(-1);

}  // namespace metal

namespace mpp {
namespace tensor_ops {
using metal::dynamic_length_v;

// ---- unsigned 4-bit element format, two per byte (0..15, widened exactly) ----
struct uint4b_format {
  static constexpr unsigned m2v_bits = 4;
  unsigned char m2v_v;
  METAL_FUNC uint4b_format() = default;
  METAL_FUNC constexpr uint4b_format(unsigned v) : m2v_v((unsigned char)(v & 0xFu)) {}
  METAL_FUNC operator float() const { return (float)m2v_v; }
};

// ---- matmul2d_descriptor(M, N, K, transposeA, transposeB, relaxed, mode) ----
// matmul2d takes the descriptor as an integer non-type template parameter (class-type NTTPs need
// C++20; the constexpr conversion is evaluated in the template argument), so it packs to a long long.
struct matmul2d_descriptor {
  enum class mode { multiply, multiply_accumulate };
  int m2v_m, m2v_n, m2v_k;
  bool m2v_ta, m2v_tb, m2v_relaxed;
  mode m2v_mode;
  // mode defaults to multiply: cholesky_mpp (and other callers) omit it.
  // A negative K is int(dynamic_extent); pack it as the 12-bit sentinel so the
  // conversion does not sign-extend over M/N. 0xFFF is not a real tile K.
  METAL_FUNC constexpr matmul2d_descriptor(int m, int n, int k, bool ta, bool tb, bool relaxed,
                                          mode md = mode::multiply)
      : m2v_m(m), m2v_n(n), m2v_k(k < 0 ? 0xFFF : k), m2v_ta(ta), m2v_tb(tb), m2v_relaxed(relaxed),
        m2v_mode(md) {}
  METAL_FUNC constexpr operator long long() const {
    return (long long)m2v_m | ((long long)m2v_n << 12) | ((long long)m2v_k << 24) | ((long long)m2v_ta << 36) |
           ((long long)m2v_tb << 37) | ((long long)m2v_relaxed << 38) |
           ((long long)(m2v_mode == mode::multiply_accumulate) << 39);
  }
};

// ---- tensor_inline: the storage tag every tensor use passes ----
struct tensor_inline {};

#ifdef M2V_MPP_COOPMAT
// Lowered by the patched clspv (clspv-patches/apply-coopmat-matmul2d.py) to one 16x16x16 f32
// OpCooperativeMatrixMulAddKHR (memory-backed OpCooperativeMatrixLoad/StoreKHR). flags must stay a
// compile-time constant: bit0 = A column-major, bit1 = B column-major, bit2 = accumulate into D; the
// layout operand has to be a constant instruction, a dynamic one fails spirv-val.
extern "C" void m2v_matmul2d_f32(const device float* a, uint lda, const device float* b, uint ldb,
                                 device float* d, uint ldd, uint flags) __attribute__((convergent));
extern "C" void m2v_matmul2d_f32_tg(const threadgroup float* a, uint lda, const threadgroup float* b,
                                    uint ldb, threadgroup float* d, uint ldd,
                                    uint flags) __attribute__((convergent));
// Tile builtins (clspv-patches/apply-coopmat-epilogue.py): one 16x16 f32 accumulator tile that stays in a
// cooperative matrix from the first multiply to the store. flags of mma: bit0/bit1 = A/B column-major, constant.
extern "C" void m2v_cm16_zero() __attribute__((convergent));
extern "C" void m2v_cm16_load(const device float* p, uint stride) __attribute__((convergent));
extern "C" void m2v_cm16_load_tg(const threadgroup float* p, uint stride) __attribute__((convergent));
extern "C" void m2v_cm16_mma(const device float* a, uint lda, const device float* b, uint ldb,
                             uint flags) __attribute__((convergent));
extern "C" void m2v_cm16_mma_tg(const threadgroup float* a, uint lda, const threadgroup float* b, uint ldb,
                                uint flags) __attribute__((convergent));
extern "C" void m2v_cm16_bias(const device float* p) __attribute__((convergent));
extern "C" void m2v_cm16_bias_tg(const threadgroup float* p) __attribute__((convergent));
// The same multiply with A and B in bfloat memory (clspv-patches/apply-coopmat-bf16-tile.py); the tile stays f32.
// The pointers are to the raw 16-bit words: only the matrix load reads them as bfloat.
extern "C" void m2v_cm16_mma_bf16(const device ushort* a, uint lda, const device ushort* b, uint ldb,
                                  uint flags) __attribute__((convergent));
extern "C" void m2v_cm16_mma_bf16_tg(const threadgroup ushort* a, uint lda, const threadgroup ushort* b, uint ldb,
                                     uint flags) __attribute__((convergent));
// Hand the tile to the lanes. share stores it to `at` in a threadgroup array of `size` floats (constant) and
// synchronizes the simdgroup; shared then reads one float, row-major from `at`, on any lane of that simdgroup.
extern "C" void m2v_cm16_share(uint at, uint size) __attribute__((convergent));
extern "C" float m2v_cm16_shared(uint i) __attribute__((convergent));
extern "C" uint m2v_cm16_length() __attribute__((convergent));
extern "C" float m2v_cm16_get(uint i) __attribute__((convergent));
extern "C" void m2v_cm16_set(uint i, float v) __attribute__((convergent));
extern "C" void m2v_cm16_store(device float* p, uint stride) __attribute__((convergent));
extern "C" void m2v_cm16_store_tg(threadgroup float* p, uint stride) __attribute__((convergent));
#endif

#ifdef M2V_MPP_COOPMAT_I8
// 8-bit tiles (clspv-patches/apply-coopmat-int8.py): one 16x16 i32 accumulator tile, fed by 16x16x16 multiplies of two
// signed (_s8) or two unsigned (_u8) operands. The signedness is in the name because SPIR-V puts it on the multiply, not
// on the matrix type. flags of mma: bit0/bit1 = A/B column-major, constant. A switch of its own: a device that has the f32
// tile need not have this one (docs/coopmat-shapes.md lists no 8-bit shape on any chip measured so far).
extern "C" void m2v_cm16i_zero() __attribute__((convergent));
extern "C" void m2v_cm16i_load(const device int* p, uint stride) __attribute__((convergent));
extern "C" void m2v_cm16i_load_tg(const threadgroup int* p, uint stride) __attribute__((convergent));
extern "C" void m2v_cm16i_mma_s8(const device char* a, uint lda, const device char* b, uint ldb,
                                 uint flags) __attribute__((convergent));
extern "C" void m2v_cm16i_mma_s8_tg(const threadgroup char* a, uint lda, const threadgroup char* b, uint ldb,
                                    uint flags) __attribute__((convergent));
extern "C" void m2v_cm16i_mma_u8(const device uchar* a, uint lda, const device uchar* b, uint ldb,
                                 uint flags) __attribute__((convergent));
extern "C" void m2v_cm16i_mma_u8_tg(const threadgroup uchar* a, uint lda, const threadgroup uchar* b, uint ldb,
                                    uint flags) __attribute__((convergent));
extern "C" void m2v_cm16i_store(device int* p, uint stride) __attribute__((convergent));
extern "C" void m2v_cm16i_store_tg(threadgroup int* p, uint stride) __attribute__((convergent));
#endif

// ---- epilogues for matmul2d::m2v_run_epilogue (a metal2vk extension, not an Apple API) ----
// An activation is any functor float -> float that does not depend on the element's position.
// silu and sigmoid use the exp(-|x|) form of the Qwen4 and Llama kernels, which does not overflow.
namespace m2v_epilogue {
struct no_bias {};
struct identity {
  METAL_FUNC float operator()(float x) const { return x; }
};
struct relu {
  METAL_FUNC float operator()(float x) const { return metal::max(x, 0.0f); }
};
struct silu {
  METAL_FUNC float operator()(float x) const {
    const float e = metal::exp(-metal::abs(x));
    return (x < 0.0f ? x * e : x) / (1.0f + e);
  }
};
struct sigmoid {
  METAL_FUNC float operator()(float x) const {
    const float e = metal::exp(-metal::abs(x));
    return (x < 0.0f ? e : 1.0f) / (1.0f + e);
  }
};
}  // namespace m2v_epilogue

// ---- dextents<I, R>: rank-R extents, all dynamic, (width, height, ...) ----
template <typename I, int R> struct dextents {
  using m2v_index = I;
  static constexpr int m2v_rank = R;
  I m2v_e[R];
  METAL_FUNC dextents() = default;
  template <typename... A> METAL_FUNC constexpr dextents(A... a) : m2v_e{(I)a...} {}
  METAL_FUNC I operator[](int i) const { return m2v_e[i]; }
};

// ---- extents<I, E0, E1, ...>: the extents written in the type (`extents<int32_t, 16, 16>()`). A tensor over them is the tensor
// over the dextents of those values. Every extent has to be a number: a dynamic one would need a value this type does not hold. ----
template <typename I, auto... E> struct extents {
  static_assert(((((unsigned long)E) != dynamic_extent) && ...), "extents<I, E...>: a dynamic extent needs dextents");
  using m2v_index = I;
  static constexpr int m2v_rank = sizeof...(E);
  METAL_FUNC constexpr extents() = default;
  METAL_FUNC constexpr I operator[](int i) const {
    const I e[] = {(I)E...};
    return e[i];
  }
};

// ---- tensor<T, dextents<I, R>, Tag>: a strided view over device/threadgroup memory.
// element (x, y) sits at element offset x * stride[0] + y * stride[1]. Default strides are packed,
// {1, extent[0]}: x is the contiguous axis, as in Apple's array<int, 2>{1, ld} example (MPP guide 1.2);
// uint4b_format packs two elements per byte. ----
template <typename T, typename Ex, typename Tag>
struct tensor {
  using m2v_elem = metal::remove_addrspace_t<T>;
  static constexpr bool m2v_q4 = metal::is_same<m2v_elem, uint4b_format>::value;
  T* m2v_p;
  long long m2v_s0, m2v_s1;
  long long m2v_n0;  // extent[0]: the length of a row, which a padded view's stride[1] is not
  long long m2v_n1;  // extent[1]: the number of rows

  METAL_FUNC tensor() = default;
  template <typename P>
  METAL_FUNC tensor(P p, Ex ex)
      : m2v_p((T*)p), m2v_s0(1), m2v_s1((long long)ex[0]), m2v_n0((long long)ex[0]), m2v_n1(m2v_rows(ex)) {}
  template <typename P, typename S>
  METAL_FUNC tensor(P p, Ex ex, S st)
      : m2v_p((T*)p), m2v_s0((long long)st[0]), m2v_s1((long long)st[1]), m2v_n0((long long)ex[0]),
        m2v_n1(m2v_rows(ex)) {}
  static METAL_FUNC long long m2v_rows(Ex ex) {
    if constexpr (Ex::m2v_rank > 1) return (long long)ex[1];
    else return 1;
  }

  // A slice has the extents that are left, so its type cannot be one with the extents written in it.
  using m2v_slice = tensor<T, dextents<typename Ex::m2v_index, Ex::m2v_rank>, Tag>;
  METAL_FUNC m2v_slice slice(long long ox, long long oy) const {
    m2v_slice r;
    if constexpr (m2v_q4) {
      const long long e = ox * m2v_s0 + oy * m2v_s1;
      r.m2v_p = (T*)((unsigned char*)m2v_p + (e >> 1));
    } else {
      r.m2v_p = &m2v_p[ox * m2v_s0 + oy * m2v_s1];
    }
    r.m2v_s0 = m2v_s0;
    r.m2v_s1 = m2v_s1;
    r.m2v_n0 = m2v_n0 - ox;
    r.m2v_n1 = m2v_n1 - oy;
    return r;
  }
  // slice<E0, E1>(x, y): the slice with static extents. dynamic_extent keeps what is left of that axis.
  template <auto E0, auto E1> METAL_FUNC m2v_slice slice(long long ox, long long oy) const {
    m2v_slice r = slice(ox, oy);
    if constexpr ((unsigned long)E0 != dynamic_extent) r.m2v_n0 = (long long)E0;
    if constexpr ((unsigned long)E1 != dynamic_extent) r.m2v_n1 = (long long)E1;
    return r;
  }

  template <typename N = float> METAL_FUNC N m2v_at(long long x, long long y) const {
    if constexpr (m2v_q4) {
      const long long e = x * m2v_s0 + y * m2v_s1;
      return (N)((((unsigned char*)m2v_p)[e >> 1] >> ((e & 1) * 4)) & 0xF);
    } else {
      return (N)m2v_p[x * m2v_s0 + y * m2v_s1];
    }
  }
};

// ---- cooperative tensor: one thread's slice of a 16-row tile ----
namespace detail {
METAL_FUNC void m2v_home(int lane, int& x, int& y) {
  x = (lane & 8) + ((lane & 1) << 2);
  y = (((lane >> 4) & 1) << 2) + ((lane >> 1) & 3);
}
METAL_FUNC void m2v_loc(int i, int lane, int band_w, int rows_per_band, int& r, int& c) {
  int x, y;
  m2v_home(lane, x, y);
  if (rows_per_band == 32) {  // one 32-lane group covers a whole 32-row tile
    r = y + (((i >> 2) & 3) << 3);
    c = x + (i & 3) + ((i >> 4) << 4);
  } else if (rows_per_band) {
    r = (lane >> 5) * rows_per_band + y + (((i >> 2) & 1) << 3);
    c = x + (i & 3) + ((i >> 3) << 4);
  } else {
    r = y + (((i >> 2) & 1) << 3);
    c = (lane >> 5) * band_w + x + (i & 3) + ((i >> 3) << 4);
  }
}
// The inverse of m2v_loc: the lane that holds element (r, c), and the element's index i in that lane's slice.
METAL_FUNC int m2v_owner(int r, int c, int band_w, int rows_per_band, int& i) {
  if (rows_per_band == 32) {
    i = (c & 3) | (((r >> 3) & 3) << 2) | ((c >> 4) << 4);
    return (c & 8) | ((c >> 2) & 1) | ((r & 3) << 1) | (((r >> 2) & 1) << 4);
  }
  const int band = c / band_w;
  const int cc = c - band * band_w;
  i = (cc & 3) | ((r & 8) ? 4 : 0) | ((cc >> 4) << 3);
  return (band << 5) | (cc & 8) | ((cc >> 2) & 1) | ((r & 3) << 1) | (((r >> 2) & 1) << 4);
}
template <typename S> struct m2v_is_coop {
  template <typename U, typename V = typename U::m2v_coop> static metal::true_type test(int);
  template <typename U> static metal::false_type test(long);
  static constexpr bool value = decltype(test<S>(0))::value;
};
template <typename P> struct m2v_is_device_ptr : metal::false_type {};
template <typename T> struct m2v_is_device_ptr<device T*> : metal::true_type {};
template <typename P> struct m2v_is_tg_ptr : metal::false_type {};
template <typename T> struct m2v_is_tg_ptr<threadgroup T*> : metal::true_type {};
#ifdef M2V_MPP_COOPMAT
// tile += A * B on 16x16 blocks, by operand type
METAL_FUNC void m2v_mma(const device float* a, uint la, const device float* b, uint lb, uint flags) {
  m2v_cm16_mma(a, la, b, lb, flags);
}
METAL_FUNC void m2v_mma(const threadgroup float* a, uint la, const threadgroup float* b, uint lb, uint flags) {
  m2v_cm16_mma_tg(a, la, b, lb, flags);
}
METAL_FUNC void m2v_mma(const device bfloat* a, uint la, const device bfloat* b, uint lb, uint flags) {
  m2v_cm16_mma_bf16((const device ushort*)a, la, (const device ushort*)b, lb, flags);
}
METAL_FUNC void m2v_mma(const threadgroup bfloat* a, uint la, const threadgroup bfloat* b, uint lb, uint flags) {
  m2v_cm16_mma_bf16_tg((const threadgroup ushort*)a, la, (const threadgroup ushort*)b, lb, flags);
}
#endif
// integer matmul2d sources: 1 = signed, 2 = unsigned, 0 = not an integer source. 4-bit elements are right operands only.
template <typename T> struct m2v_int_src { static constexpr int v = 0; static constexpr bool left = false; };
template <> struct m2v_int_src<char> { static constexpr int v = 1; static constexpr bool left = true; };
template <> struct m2v_int_src<signed char> { static constexpr int v = 1; static constexpr bool left = true; };
template <> struct m2v_int_src<unsigned char> { static constexpr int v = 2; static constexpr bool left = true; };
template <> struct m2v_int_src<uint4b_format> { static constexpr int v = 2; static constexpr bool left = false; };
#ifdef M2V_MPP_COOPMAT_I8
template <uint FLAGS> METAL_FUNC void m2v_mma_i8(const device char* a, uint la, const device char* b, uint lb) {
  m2v_cm16i_mma_s8(a, la, b, lb, FLAGS);
}
template <uint FLAGS> METAL_FUNC void m2v_mma_i8(const threadgroup char* a, uint la, const threadgroup char* b, uint lb) {
  m2v_cm16i_mma_s8_tg(a, la, b, lb, FLAGS);
}
template <uint FLAGS> METAL_FUNC void m2v_mma_i8(const device uchar* a, uint la, const device uchar* b, uint lb) {
  m2v_cm16i_mma_u8(a, la, b, lb, FLAGS);
}
template <uint FLAGS> METAL_FUNC void m2v_mma_i8(const threadgroup uchar* a, uint la, const threadgroup uchar* b, uint lb) {
  m2v_cm16i_mma_u8_tg(a, la, b, lb, FLAGS);
}
#endif
}  // namespace detail

template <typename T, int ROWS, int COLS, int LANES>
struct cooperative_tensor {
  using m2v_coop = int;
  using m2v_elem = metal::remove_addrspace_t<T>;
  static constexpr int m2v_rows = ROWS;
  static constexpr int m2v_cols = COLS;
  static constexpr int m2v_elems = ROWS * COLS / LANES;
  // the 32-lane groups tile rows when the tile is taller than one group's 16 rows, columns otherwise
  static constexpr int m2v_rows_per_band =
      (ROWS >= 16 * (LANES / M2V_SUBGROUP) && ROWS % (LANES / M2V_SUBGROUP) == 0) ? ROWS / (LANES / M2V_SUBGROUP) : 0;
  static_assert(m2v_rows_per_band == 0 || m2v_rows_per_band == 16 || (m2v_rows_per_band == 32 && LANES == M2V_SUBGROUP),
                "matmul2d emulation covers 16-row and 32-row tiles");
  static constexpr int m2v_band_w = m2v_rows_per_band ? COLS : COLS / (LANES / M2V_SUBGROUP);
  m2v_elem m2v_v[m2v_elems];

  // this thread's lane in the op's tile, including the execution_simdgroups<N> band
  METAL_FUNC int m2v_lane() const {
    return (int)get_sub_group_local_id() +
           ((LANES > M2V_SUBGROUP ? (int)get_sub_group_id() & (LANES / M2V_SUBGROUP - 1) : 0) << 5);
  }

  METAL_FUNC m2v_elem& operator[](int i) { return m2v_v[i]; }
  METAL_FUNC const m2v_elem& operator[](int i) const { return m2v_v[i]; }
  METAL_FUNC metal::array<int, 2> get_multidimensional_index(int i) const {
    metal::array<int, 2> ids;
    int r, c;
    detail::m2v_loc(i, m2v_lane(), m2v_band_w, m2v_rows_per_band, r, c);
    ids[0] = c;
    ids[1] = r;
    return ids;
  }

  // Apple's cooperative_tensor::get_capacity is uint16_t. cholesky_mpp compares it with ushort.
  METAL_FUNC ushort get_capacity() const { return (ushort)m2v_elems; }

  // False for a lane slot whose (row, column) falls outside the tile. cholesky_mpp
  // skips those when subtracting the panel product into the trailing triangle.
  METAL_FUNC bool is_valid_element(int i) const {
    if (i < 0 || i >= m2v_elems) return false;
    int r, c;
    detail::m2v_loc(i, m2v_lane(), m2v_band_w, m2v_rows_per_band, r, c);
    return r >= 0 && c >= 0 && r < m2v_rows && c < m2v_cols;
  }

  // Cooperative load/store of a tensor view. cholesky_mpp loads the destination tile,
  // updates valid elements, and stores it back. One argument: the tensor slice.
  template <typename Src>
  METAL_FUNC void load(const Src& src) {
    const int lane = m2v_lane();
    for (int i = 0; i < m2v_elems; i++) {
      if (!is_valid_element(i)) continue;
      int r, c;
      detail::m2v_loc(i, lane, m2v_band_w, m2v_rows_per_band, r, c);
      m2v_v[i] = (m2v_elem)src.m2v_at(c, r);
    }
  }
  template <typename Dst>
  METAL_FUNC void store(Dst dst) const {
    const int lane = m2v_lane();
    for (int i = 0; i < m2v_elems; i++) {
      if (!is_valid_element(i)) continue;
      int r, c;
      detail::m2v_loc(i, lane, m2v_band_w, m2v_rows_per_band, r, c);
      dst.m2v_p[c * dst.m2v_s0 + r * dst.m2v_s1] = (typename Dst::m2v_elem)m2v_v[i];
    }
  }
};

// ---- the matmul2d op ----
template <typename S> struct m2v_scope_lanes { static constexpr int v = M2V_SUBGROUP; static constexpr int n = 1; };
template <int N> struct m2v_scope_lanes<metal::execution_simdgroups<N>> {
  static constexpr int v = M2V_SUBGROUP * N;
  static constexpr int n = N;
};

template <long long DESC, typename SCOPE>
struct matmul2d {
  static constexpr int m2v_m = (int)(DESC & 0xFFF), m2v_n = (int)((DESC >> 12) & 0xFFF), m2v_k = (int)((DESC >> 24) & 0xFFF);
  static constexpr bool m2v_ta = (DESC >> 36) & 1, m2v_tb = (DESC >> 37) & 1;
  static constexpr bool m2v_acc = (DESC >> 39) & 1;
  static constexpr int m2v_lanes = m2v_scope_lanes<SCOPE>::v;
  static constexpr int m2v_sn = m2v_scope_lanes<SCOPE>::n;

  // A cooperative operand holds its matrix as stored: M x K and K x N, or K x M and N x K under the transpose flags. MLX
  // fills a transposed operand that way (steel/gemm/nax.h, BaseNAXFrag::mma): 16-row fragments one below the other.
  template <typename A>
  using m2v_left = cooperative_tensor<metal::remove_addrspace_t<A>, m2v_ta ? m2v_k : m2v_m, m2v_ta ? m2v_m : m2v_k, m2v_lanes>;
  template <typename B>
  using m2v_right = cooperative_tensor<metal::remove_addrspace_t<B>, m2v_tb ? m2v_n : m2v_k, m2v_tb ? m2v_k : m2v_n, m2v_lanes>;

  template <typename A, typename B, typename C>
  METAL_FUNC m2v_left<A> get_left_input_cooperative_tensor() const {
    return {};
  }
  template <typename A, typename B, typename C, typename L>
  METAL_FUNC m2v_left<A> get_left_input_cooperative_tensor(const L& src) const {
    using out = m2v_left<A>;
    out r;
    for (int i = 0; i < out::m2v_elems; i++) r[i] = (typename out::m2v_elem)src[i];
    return r;
  }
  template <typename A, typename B, typename C>
  METAL_FUNC m2v_right<B> get_right_input_cooperative_tensor() const {
    return {};
  }
  template <typename A, typename B, typename C>
  METAL_FUNC cooperative_tensor<C, m2v_m, m2v_n, m2v_lanes> get_destination_cooperative_tensor() const {
    return {};
  }

  // D = op(A) * op(B) (+ D): every lane computes its own destination elements, in fp32 or, for an int32 destination,
  // in 32-bit integers.
  template <typename SA, typename SB, typename SC>
  METAL_FUNC void run(const SA& a, const SB& b, SC& c) const {
    typedef detail::m2v_int_src<typename SA::m2v_elem> m2v_ia;
    typedef detail::m2v_int_src<typename SB::m2v_elem> m2v_ib;
    static_assert(!__is_integral(typename SC::m2v_elem) || metal::is_same<typename SC::m2v_elem, int>::value,
                  "matmul2d integer destinations are int32_t only");
    static_assert(!metal::is_same<typename SC::m2v_elem, int>::value || (m2v_ia::left && m2v_ia::v == m2v_ib::v),
                  "matmul2d to int32_t takes int8_t x int8_t, uint8_t x uint8_t or uint8_t x uint4b_format");
#ifdef M2V_MPP_COOPMAT_I8
    if constexpr (metal::is_same<typename SC::m2v_elem, int>::value) {
      if (m2v_int_tiles(a, b, c)) return;
    }
#endif
    if constexpr (!detail::m2v_is_coop<SC>::value) {
      // device/threadgroup tensor destination. Element (r, col) of the MxN result sits at
      // c.m2v_p[col * s0 + r * s1]; packed storage has s0 == 1.
#ifdef M2V_MPP_COOPMAT
      if constexpr (!detail::m2v_is_coop<SA>::value && !detail::m2v_is_coop<SB>::value) {  // those have no pointer
      constexpr bool m2v_all_dev =
          detail::m2v_is_device_ptr<decltype(a.m2v_p)>::value &&
          detail::m2v_is_device_ptr<decltype(b.m2v_p)>::value &&
          detail::m2v_is_device_ptr<decltype(c.m2v_p)>::value;
      constexpr bool m2v_all_tg =
          detail::m2v_is_tg_ptr<decltype(a.m2v_p)>::value &&
          detail::m2v_is_tg_ptr<decltype(b.m2v_p)>::value &&
          detail::m2v_is_tg_ptr<decltype(c.m2v_p)>::value;
      // The builtin lowers at subgroup scope: every simdgroup would run the same call against the
      // same bands, so accumulate races on D. Multi-simdgroup scopes take the emulated path, which
      // partitions the tile across all lanes.
      if constexpr (m2v_m == 16 && m2v_k == 16 && (m2v_n % 16) == 0 && m2v_n <= 32 && m2v_sn == 1 &&
                    (m2v_all_dev || m2v_all_tg) &&
                    metal::is_same<typename SA::m2v_elem, float>::value &&
                    metal::is_same<typename SB::m2v_elem, float>::value &&
                    metal::is_same<typename SC::m2v_elem, float>::value) {
        // Cooperative-matrix lowering: the 16x16x16 f32 tile, one call per 16-wide N band. The transpose
        // flags pick the load's RowMajor/ColumnMajor operand and are constexpr, so flags folds to a
        // constant (the layout operand must be one). Packed storage only; any other stride runs the
        // emulated path below rather than compute a silently wrong matrix. Device and threadgroup
        // tensors take separate entry points: extern "C" cannot overload on address space.
        const bool packed = a.m2v_s0 == 1 && b.m2v_s0 == 1 && c.m2v_s0 == 1;
        if (packed) {
          const uint flags = (m2v_ta ? 1u : 0u) | (m2v_tb ? 2u : 0u) | (m2v_acc ? 4u : 0u);
          for (int nb = 0; nb < m2v_n / 16; nb++) {
            const auto bp = b.m2v_p + (m2v_tb ? (long long)nb * 16 * b.m2v_s1 : (long long)nb * 16);
            const auto dp = c.m2v_p + (long long)nb * 16;
            if constexpr (m2v_all_tg)
              m2v_matmul2d_f32_tg(a.m2v_p, (uint)a.m2v_s1, bp, (uint)b.m2v_s1, dp, (uint)c.m2v_s1,
                                  flags);
            else
              m2v_matmul2d_f32(a.m2v_p, (uint)a.m2v_s1, bp, (uint)b.m2v_s1, dp, (uint)c.m2v_s1,
                               flags);
          }
          return;
        }
      }
      }
#endif
      m2v_emulate(a, b, c, m2v_epilogue::no_bias{}, m2v_epilogue::identity{});
      return;
    }
    if constexpr (detail::m2v_is_coop<SC>::value) {
    static_assert(SC::m2v_rows_per_band == 0 || SC::m2v_rows_per_band == 16 || (SC::m2v_rows_per_band == 32 && m2v_lanes == M2V_SUBGROUP),
                  "matmul2d emulation covers 16-row and 32-row tiles");
    static_assert(!detail::m2v_is_coop<SA>::value || m2v_sn == 1, "cooperative sources are single-simdgroup");
    static_assert(!detail::m2v_is_coop<SB>::value || m2v_sn == 1, "cooperative sources are single-simdgroup");
#ifdef M2V_MPP_COOPMAT
    if constexpr (m2v_matrix_sources<SA, SB>() && m2v_m % 16 == 0 && SC::m2v_band_w % 16 == 0 &&
                  (SC::m2v_rows_per_band != 0 || m2v_m == 16)) {
      m2v_run_tiles(a, b, c);
      return;
    }
#endif
    const int lane = c.m2v_lane();
    const int kn = m2v_klen(a, b);
    for (int i = 0; i < SC::m2v_elems; i++) {
      int r, col;
      detail::m2v_loc(i, lane, SC::m2v_band_w, SC::m2v_rows_per_band, r, col);
      if constexpr (metal::is_same<typename SC::m2v_elem, int>::value) {
        c[i] = m2v_int_sum(a, b, r, col, m2v_acc ? c[i] : 0);
      } else {
        float acc = m2v_acc ? (float)c[i] : 0.0f;
        for (int k = 0; k < kn; k++) {
          acc = ::fma(m2v_a(a, r, k), m2v_b(b, k, col), acc);
        }
        c[i] = (typename SC::m2v_elem)acc;
      }
    }
    }
  }

  // metal2vk extension, not an Apple API: D = post(op(A) * op(B) (+ D) + bias) into a tensor destination.
  // bias is a pointer to N values, one per column (a Linear layer's output features), or no_bias{}. Under
  // -DM2V_MPP_COOPMAT, packed f32 tensors with M, N and K in multiples of 16 keep each 16x16 tile in a
  // cooperative matrix from the first multiply to the store. Everything else runs the per-lane emulation
  // with the same order of operations: accumulate over K, then add the bias, then apply post.
  template <typename SA, typename SB, typename SC, typename BIAS, typename POST>
  METAL_FUNC void m2v_run_epilogue(const SA& a, const SB& b, SC& c, BIAS bias, POST post) const {
    static_assert(!detail::m2v_is_coop<SA>::value && !detail::m2v_is_coop<SB>::value && !detail::m2v_is_coop<SC>::value,
                  "m2v_run_epilogue takes tensor operands and a tensor destination");
    static_assert(!__is_integral(typename SC::m2v_elem), "m2v_run_epilogue computes in fp32: the destination must be floating point");
#ifdef M2V_MPP_COOPMAT
    constexpr bool has_bias = !metal::is_same<BIAS, m2v_epilogue::no_bias>::value;
    constexpr bool all_dev = detail::m2v_is_device_ptr<decltype(a.m2v_p)>::value &&
                             detail::m2v_is_device_ptr<decltype(b.m2v_p)>::value &&
                             detail::m2v_is_device_ptr<decltype(c.m2v_p)>::value;
    constexpr bool all_tg = detail::m2v_is_tg_ptr<decltype(a.m2v_p)>::value &&
                            detail::m2v_is_tg_ptr<decltype(b.m2v_p)>::value &&
                            detail::m2v_is_tg_ptr<decltype(c.m2v_p)>::value;
    constexpr bool bias_ok = !has_bias || metal::is_same<BIAS, const device float*>::value ||
                             metal::is_same<BIAS, device float*>::value ||
                             metal::is_same<BIAS, const threadgroup float*>::value ||
                             metal::is_same<BIAS, threadgroup float*>::value;
    // Each simdgroup owns whole tiles, so no two of them touch the same element of D: 16-row slabs when the
    // tile has one per simdgroup, 16-column bands otherwise. m2v_loc splits the emulated tile the same way.
    constexpr bool by_rows = m2v_m % (16 * m2v_sn) == 0;
    constexpr bool by_cols = !by_rows && m2v_n % (16 * m2v_sn) == 0;
    if constexpr (m2v_m % 16 == 0 && m2v_n % 16 == 0 && m2v_k % 16 == 0 && (by_rows || by_cols) &&
                  (all_dev || all_tg) && bias_ok && metal::is_same<typename SA::m2v_elem, float>::value &&
                  metal::is_same<typename SB::m2v_elem, float>::value &&
                  metal::is_same<typename SC::m2v_elem, float>::value) {
      if (a.m2v_s0 == 1 && b.m2v_s0 == 1 && c.m2v_s0 == 1) {
        constexpr uint flags = (m2v_ta ? 1u : 0u) | (m2v_tb ? 2u : 0u);
        constexpr int rows = by_rows ? m2v_m / m2v_sn : m2v_m;
        constexpr int cols = by_rows ? m2v_n : m2v_n / m2v_sn;
        const int sg = m2v_sn > 1 ? (int)get_sub_group_id() & (m2v_sn - 1) : 0;
        const int r0 = by_rows ? sg * rows : 0;
        const int c0 = by_rows ? 0 : sg * cols;
        for (int r = r0; r < r0 + rows; r += 16) {
          for (int n = c0; n < c0 + cols; n += 16) {
            const auto d = c.m2v_p + (r * c.m2v_s1 + n);
            if constexpr (!m2v_acc)
              m2v_cm16_zero();
            else if constexpr (all_tg)
              m2v_cm16_load_tg(d, (uint)c.m2v_s1);
            else
              m2v_cm16_load(d, (uint)c.m2v_s1);
            for (int k = 0; k < m2v_k; k += 16) {
              const auto pa = a.m2v_p + (m2v_ta ? k * a.m2v_s1 + r : r * a.m2v_s1 + k);
              const auto pb = b.m2v_p + (m2v_tb ? n * b.m2v_s1 + k : k * b.m2v_s1 + n);
              if constexpr (all_tg)
                m2v_cm16_mma_tg(pa, (uint)a.m2v_s1, pb, (uint)b.m2v_s1, flags);
              else
                m2v_cm16_mma(pa, (uint)a.m2v_s1, pb, (uint)b.m2v_s1, flags);
            }
            if constexpr (has_bias) {
              if constexpr (detail::m2v_is_tg_ptr<BIAS>::value)
                m2v_cm16_bias_tg(bias + n);
              else
                m2v_cm16_bias(bias + n);
            }
            if constexpr (!metal::is_same<POST, m2v_epilogue::identity>::value) {
              const uint len = m2v_cm16_length();
              for (uint i = 0; i < len; i++) m2v_cm16_set(i, post(m2v_cm16_get(i)));
            }
            if constexpr (all_tg)
              m2v_cm16_store_tg(d, (uint)c.m2v_s1);
            else
              m2v_cm16_store(d, (uint)c.m2v_s1);
          }
        }
        return;
      }
    }
#endif
    m2v_emulate(a, b, c, bias, post);
  }

 private:
  static constexpr bool m2v_dyn_k = m2v_k == 0xFFF;  // the descriptor's mark for a K known only at run time

  // K of this call: the descriptor's, else the inner extent of a tensor operand
  template <typename SA, typename SB>
  METAL_FUNC int m2v_klen(const SA& a, const SB& b) const {
    if constexpr (!m2v_dyn_k) {
      return m2v_k;
    } else if constexpr (!detail::m2v_is_coop<SA>::value) {
      return (int)(m2v_ta ? a.m2v_n1 : a.m2v_n0);
    } else {
      static_assert(!detail::m2v_is_coop<SB>::value, "a run-time K needs a tensor operand to take it from");
      return (int)(m2v_tb ? b.m2v_n0 : b.m2v_n1);
    }
  }

#ifdef M2V_MPP_COOPMAT
  // Both operands are float tensors or both bfloat tensors, in the same kind of memory. On clang < 20 bfloat is a
  // struct, so its buffers are arrays of structs, and a matrix load needs a pointer into an array of scalars.
#ifdef M2V_BFLOAT_STRUCT
  static constexpr bool m2v_bf16_loads = false;
#else
  static constexpr bool m2v_bf16_loads = true;
#endif
  template <typename SA, typename SB> static constexpr bool m2v_matrix_sources() {
    if constexpr (detail::m2v_is_coop<SA>::value || detail::m2v_is_coop<SB>::value) {
      return false;
    } else {
      using PA = decltype(SA::m2v_p);
      using PB = decltype(SB::m2v_p);
      using EA = typename SA::m2v_elem;
      return metal::is_same<EA, typename SB::m2v_elem>::value &&
             (metal::is_same<EA, float>::value || (m2v_bf16_loads && metal::is_same<EA, bfloat>::value)) &&
             ((detail::m2v_is_device_ptr<PA>::value && detail::m2v_is_device_ptr<PB>::value) ||
              (detail::m2v_is_tg_ptr<PA>::value && detail::m2v_is_tg_ptr<PB>::value));
    }
  }

  // Cooperative-tensor destination. Each eight elements of a lane's slice lie in one 16x16 tile of the simdgroup's
  // band. The tile is multiplied as a cooperative matrix over the whole 16-wide blocks of K, then handed to the
  // lanes through threadgroup memory: which lane holds which component of a matrix is implementation-defined, and
  // get_multidimensional_index promises the layout of m2v_loc. The rest of K is added per lane.
  // A tile that crosses the edge of A or B is computed per lane, without reading past the edge; its elements
  // outside the tensors get no product. So is every tile when the threadgroup is not exactly the op's simdgroups:
  // each simdgroup needs its own part of the threadgroup array.
  template <typename SA, typename SB, typename SC>
  METAL_FUNC void m2v_run_tiles(const SA& a, const SB& b, SC& c) const {
    constexpr uint flags = (m2v_ta ? 1u : 0u) | (m2v_tb ? 2u : 0u);
    const int kn = m2v_klen(a, b), k16 = kn & ~15;
    const int rows = (int)(m2v_ta ? a.m2v_n0 : a.m2v_n1), cols = (int)(m2v_tb ? b.m2v_n1 : b.m2v_n0);
    const int lane = c.m2v_lane(), first = lane & ~(M2V_SUBGROUP - 1), at = first / M2V_SUBGROUP * 256;
    const bool matrices = k16 > 0 && a.m2v_s0 == 1 && b.m2v_s0 == 1 && (int)get_num_sub_groups() == m2v_sn;
    for (int t = 0; t < SC::m2v_elems; t += 8) {
      int r0, c0;  // the tile's corner: the simdgroup's first lane holds it
      detail::m2v_loc(t, first, SC::m2v_band_w, SC::m2v_rows_per_band, r0, c0);
      const bool whole = matrices && r0 + 16 <= rows && c0 + 16 <= cols;
      if (whole) {
        m2v_cm16_zero();
        for (int k = 0; k < k16; k += 16)
          detail::m2v_mma(a.m2v_p + (m2v_ta ? k * a.m2v_s1 + r0 : r0 * a.m2v_s1 + k), (uint)a.m2v_s1,
                          b.m2v_p + (m2v_tb ? c0 * b.m2v_s1 + k : k * b.m2v_s1 + c0), (uint)b.m2v_s1, flags);
        m2v_cm16_share((uint)at, (uint)(m2v_sn * 256));
      }
      for (int i = t; i < t + 8; i++) {
        int r, col;
        detail::m2v_loc(i, lane, SC::m2v_band_w, SC::m2v_rows_per_band, r, col);
        float acc = m2v_acc ? (float)c[i] : 0.0f;
        if (whole) acc += m2v_cm16_shared((uint)(at + (r - r0) * 16 + (col - c0)));
        const int k1 = r < rows && col < cols ? kn : 0;
        for (int k = whole ? k16 : 0; k < k1; k++) acc = ::fma(m2v_a(a, r, k), m2v_b(b, k, col), acc);
        c[i] = (typename SC::m2v_elem)acc;
      }
    }
  }
#endif

  // One element of an int32 product. Unsigned arithmetic because signed overflow is undefined; the bits are the same, and
  // they are what a cooperative matrix without SaturatingAccumulation keeps.
  template <typename SA, typename SB>
  METAL_FUNC int m2v_int_sum(const SA& a, const SB& b, int r, int col, int start) const {
    const int kn = m2v_klen(a, b);
    uint acc = (uint)start;
    for (int k = 0; k < kn; k++) acc += (uint)(m2v_a<int>(a, r, k) * m2v_b<int>(b, k, col));
    return (int)acc;
  }
#ifdef M2V_MPP_COOPMAT_I8
  // The int8 cooperative-matrix path: true when it computed D. It takes 8-bit tensors, all device or all threadgroup, with
  // innermost stride 1 and M, N and K in multiples of 16; each tile stays in one matrix from the first multiply to the store.
  template <typename SA, typename SB, typename SC>
  METAL_FUNC bool m2v_int_tiles(const SA& a, const SB& b, SC& c) const {
    typedef typename SA::m2v_elem ea;
    if constexpr (detail::m2v_is_coop<SA>::value || detail::m2v_is_coop<SB>::value || detail::m2v_is_coop<SC>::value) {
      return false;
    } else {
      constexpr bool all_dev = detail::m2v_is_device_ptr<decltype(a.m2v_p)>::value &&
                               detail::m2v_is_device_ptr<decltype(b.m2v_p)>::value &&
                               detail::m2v_is_device_ptr<decltype(c.m2v_p)>::value;
      constexpr bool all_tg = detail::m2v_is_tg_ptr<decltype(a.m2v_p)>::value &&
                              detail::m2v_is_tg_ptr<decltype(b.m2v_p)>::value &&
                              detail::m2v_is_tg_ptr<decltype(c.m2v_p)>::value;
      constexpr bool bytes = metal::is_same<ea, typename SB::m2v_elem>::value &&
                             (metal::is_same<ea, char>::value || metal::is_same<ea, uchar>::value);
      // whole tiles per simdgroup, split as in m2v_run_epilogue
      constexpr bool by_rows = m2v_m % (16 * m2v_sn) == 0;
      constexpr bool by_cols = !by_rows && m2v_n % (16 * m2v_sn) == 0;
      if constexpr (m2v_m % 16 == 0 && m2v_n % 16 == 0 && m2v_k % 16 == 0 && (by_rows || by_cols) && (all_dev || all_tg) &&
                    bytes && (m2v_sn & (m2v_sn - 1)) == 0) {
        if (a.m2v_s0 != 1 || b.m2v_s0 != 1 || c.m2v_s0 != 1) return false;
        constexpr uint flags = (m2v_ta ? 1u : 0u) | (m2v_tb ? 2u : 0u);
        constexpr int rows = by_rows ? m2v_m / m2v_sn : m2v_m;
        constexpr int cols = by_rows ? m2v_n : m2v_n / m2v_sn;
        const int sg = m2v_sn > 1 ? (int)get_sub_group_id() & (m2v_sn - 1) : 0;
        const int r0 = by_rows ? sg * rows : 0;
        const int c0 = by_rows ? 0 : sg * cols;
        for (int r = r0; r < r0 + rows; r += 16) {
          for (int n = c0; n < c0 + cols; n += 16) {
            const auto d = c.m2v_p + (r * c.m2v_s1 + n);
            if constexpr (!m2v_acc)
              m2v_cm16i_zero();
            else if constexpr (all_tg)
              m2v_cm16i_load_tg(d, (uint)c.m2v_s1);
            else
              m2v_cm16i_load(d, (uint)c.m2v_s1);
            for (int k = 0; k < m2v_k; k += 16) {
              const auto pa = a.m2v_p + (m2v_ta ? k * a.m2v_s1 + r : r * a.m2v_s1 + k);
              const auto pb = b.m2v_p + (m2v_tb ? n * b.m2v_s1 + k : k * b.m2v_s1 + n);
              detail::m2v_mma_i8<flags>(pa, (uint)a.m2v_s1, pb, (uint)b.m2v_s1);
            }
            if constexpr (all_tg)
              m2v_cm16i_store_tg(d, (uint)c.m2v_s1);
            else
              m2v_cm16i_store(d, (uint)c.m2v_s1);
          }
        }
        return true;
      } else {
        return false;
      }
    }
  }
#endif
  // Tensor destination, emulated: every lane computes and writes the mpp fragment elements m2v_loc assigns it.
  template <typename SA, typename SB, typename SC, typename BIAS, typename POST>
  METAL_FUNC void m2v_emulate(const SA& a, const SB& b, SC& c, BIAS bias, POST post) const {
      static constexpr int t_lanes = m2v_lanes;
      static constexpr int t_rpb =
          (m2v_m >= 16 * (t_lanes / M2V_SUBGROUP) && m2v_m % (t_lanes / M2V_SUBGROUP) == 0)
              ? m2v_m / (t_lanes / M2V_SUBGROUP)
              : 0;
      static constexpr int t_band_w = t_rpb ? m2v_n : m2v_n / (t_lanes / M2V_SUBGROUP);
      static constexpr int t_elems = m2v_m * m2v_n / t_lanes;
      // m2v_loc's fixed fragment decode tiles exactly the domain the cooperative_tensor static_assert
      // admits; any other M/N/lane count writes out of bounds or drops elements, so refuse it at
      // compile time instead of corrupting device or threadgroup memory.
      static_assert(t_lanes % M2V_SUBGROUP == 0,
                    "matmul2d emulation needs a whole number of simdgroups");
      // a simdgroup finds its band with a mask, here and in m2v_run_epilogue's tile path
      static_assert((m2v_sn & (m2v_sn - 1)) == 0,
                    "matmul2d tensor destination needs a power-of-two execution_simdgroups count");
      static_assert(t_rpb == 0 || t_rpb == 16 || (t_rpb == 32 && t_lanes == M2V_SUBGROUP),
                    "matmul2d tensor destination covers 16-row and 32-row tiles only");
      static_assert((t_rpb == 16 || t_rpb == 32) ? (m2v_n % 16) == 0
                                                : (m2v_m == 8 && m2v_n == t_lanes / 2) ||
                                                      (m2v_m == 16 && (m2v_n % (t_lanes / 2)) == 0),
                    "matmul2d tensor destination needs 16-column bands "
                    "(8xN single-band tiles take N == lanes/2, 16xN take N % lanes/2 == 0)");
      static_assert((m2v_m * m2v_n) % t_lanes == 0,
                    "matmul2d tensor destination must divide evenly across lanes");
      static_assert(!metal::is_same<typename SC::m2v_elem, uint4b_format>::value,
                    "matmul2d tensor destination cannot store packed uint4b elements");
      const int lane =
          (int)get_sub_group_local_id() +
          ((t_lanes > M2V_SUBGROUP ? (int)get_sub_group_id() & (t_lanes / M2V_SUBGROUP - 1) : 0) << 5);
      const int kn = m2v_klen(a, b);
      for (int i = 0; i < t_elems; i++) {
        int r, col;
        detail::m2v_loc(i, lane, t_band_w, t_rpb, r, col);
        if constexpr (metal::is_same<typename SC::m2v_elem, int>::value) {
          const auto d = c.m2v_p + (col * c.m2v_s0 + r * c.m2v_s1);
          *d = m2v_int_sum(a, b, r, col, m2v_acc ? *d : 0);
        } else {
          float acc = m2v_acc ? (float)c.m2v_at(col, r) : 0.0f;
          for (int k = 0; k < kn; k++) {
            acc = ::fma(m2v_a(a, r, k), m2v_b(b, k, col), acc);
          }
          if constexpr (!metal::is_same<BIAS, m2v_epilogue::no_bias>::value) acc += (float)bias[col];
          c.m2v_p[col * c.m2v_s0 + r * c.m2v_s1] = (typename SC::m2v_elem)post(acc);
        }
      }
  }
  // source reads: (r, k) from the left operand, (k, c) from the right one; tensor views read
  // memory (the transpose flags pick the stored orientation), cooperative tensors read the
  // owning lane's element through a subgroup shuffle
  //
  // A shuffle returns what the other lane passed, so all lanes have to pass the same element of their slice. VARY has the bits
  // of the element index that differ between lanes: none for an untransposed operand, whose (r, k) or (k, c) differ between
  // lanes only by the lane's home position. The transpose turns two column bits of the left operand (r & 3) and one row bit of
  // the right one (c & 8) into home position, and those bits are tried in turn.
  template <int VARY, typename N, typename S>
  METAL_FUNC N m2v_fetch(const S& s, int r, int c) const {
    int i;
    const uint l = (uint)detail::m2v_owner(r, c, S::m2v_band_w, S::m2v_rows_per_band, i);
    if constexpr (VARY == 0) {
      return sub_group_shuffle((N)s.m2v_v[i], l);
    } else {
      N out = (N)0;
      for (int j = 0; j <= VARY; j += VARY & -VARY) {
        const N v = sub_group_shuffle((N)s.m2v_v[(i & ~VARY) | j], l);
        if ((i & VARY) == j) out = v;
      }
      return out;
    }
  }
  template <typename N = float, typename S>
  METAL_FUNC N m2v_a(const S& a, int r, int k) const {
    if constexpr (detail::m2v_is_coop<S>::value) {
      return m2v_fetch<m2v_ta ? 3 : 0, N>(a, m2v_ta ? k : r, m2v_ta ? r : k);
    } else {
      return a.template m2v_at<N>(m2v_ta ? r : k, m2v_ta ? k : r);
    }
  }
  template <typename N = float, typename S>
  METAL_FUNC N m2v_b(const S& b, int k, int c) const {
    if constexpr (detail::m2v_is_coop<S>::value) {
      return m2v_fetch<m2v_tb ? 4 : 0, N>(b, m2v_tb ? c : k, m2v_tb ? k : c);
    } else {
      return b.template m2v_at<N>(m2v_tb ? k : c, m2v_tb ? c : k);
    }
  }
};

// ---- convolution2d: 1x1 f32 NHWC/HWIO lowered to the same 16x16x16 cooperative-matrix tile ----
// Apple's descriptor is a class NTTP. This shim stores the fields and, for the one shape the
// cooperative-matrix path can load without a gather, uses the m2v_cm16_* tile builtins. Kh or Kw other than 1
// stays on the scalar loop: SPV_KHR_cooperative_matrix has no element insert, so an im2col gather
// cannot be built into a cooperative matrix. The tensors are the GEMM views: activation is
// spatial x Cin, weights are (Kh*Kw*Cin) x Cout, destination is spatial x Cout. run() covers 16 spatial
// rows. Cin and Cout are the row lengths (extent[0]) of the activation and the destination.
struct convolution2d_descriptor {
  enum class mode { multiply = 0, multiply_accumulate = 1 };
  enum class activation_layout { nhwc };
  enum class weights_layout { hwio };
  int m2v_kh, m2v_kw, m2v_sy, m2v_sx, m2v_dy, m2v_dx, m2v_groups;
  bool m2v_relaxed;
  mode m2v_mode;
  METAL_FUNC constexpr convolution2d_descriptor(int kh, int kw, int sy = 1, int sx = 1, int dy = 1,
                                               int dx = 1, int groups = 1, bool relaxed = false,
                                               mode md = mode::multiply)
      : m2v_kh(kh), m2v_kw(kw), m2v_sy(sy), m2v_sx(sx), m2v_dy(dy), m2v_dx(dx), m2v_groups(groups),
        m2v_relaxed(relaxed), m2v_mode(md) {}
};

template <typename SCOPE>
struct convolution2d {
  convolution2d_descriptor m2v_desc;
  METAL_FUNC explicit convolution2d(convolution2d_descriptor d) : m2v_desc(d) {}

  template <typename Act, typename W, typename Dst>
  METAL_FUNC void run(const Act& act, const W& w, Dst& dst) const {
    const int kh = m2v_desc.m2v_kh, kw = m2v_desc.m2v_kw;
    const bool contract = kh == 1 && kw == 1 && m2v_desc.m2v_sy == 1 && m2v_desc.m2v_sx == 1 &&
                          m2v_desc.m2v_dy == 1 && m2v_desc.m2v_dx == 1 && m2v_desc.m2v_groups == 1;
    const bool acc = m2v_desc.m2v_mode == convolution2d_descriptor::mode::multiply_accumulate;
    const int cin = (int)act.m2v_n0, cout = (int)dst.m2v_n0;
#ifdef M2V_MPP_COOPMAT
    constexpr bool all_dev = detail::m2v_is_device_ptr<decltype(act.m2v_p)>::value &&
                             detail::m2v_is_device_ptr<decltype(w.m2v_p)>::value &&
                             detail::m2v_is_device_ptr<decltype(dst.m2v_p)>::value;
    constexpr bool all_tg = detail::m2v_is_tg_ptr<decltype(act.m2v_p)>::value &&
                            detail::m2v_is_tg_ptr<decltype(w.m2v_p)>::value &&
                            detail::m2v_is_tg_ptr<decltype(dst.m2v_p)>::value;
    if constexpr ((all_dev || all_tg) && metal::is_same<typename Act::m2v_elem, float>::value &&
                  metal::is_same<typename W::m2v_elem, float>::value &&
                  metal::is_same<typename Dst::m2v_elem, float>::value) {
      // Packed innermost stride only; any other stride takes the scalar loop below. Each 16x16 output tile
      // stays in one cooperative matrix across the K bands. Storing D and loading it back for the next band
      // would race: which invocation accesses an element is implementation-dependent.
      const bool packed = act.m2v_s0 == 1 && w.m2v_s0 == 1 && dst.m2v_s0 == 1;
      if (contract && packed && (cin == 16 || cin == 32) && (cout == 16 || cout == 32) &&
          m2v_scope_lanes<SCOPE>::n == 1) {
        const uint la = (uint)act.m2v_s1, lw = (uint)w.m2v_s1, ld = (uint)dst.m2v_s1;
        for (int n = 0; n < cout; n += 16) {
          const auto dp = dst.m2v_p + n;
          if (!acc)
            m2v_cm16_zero();
          else if constexpr (all_tg)
            m2v_cm16_load_tg(dp, ld);
          else
            m2v_cm16_load(dp, ld);
          for (int k = 0; k < cin; k += 16) {
            const auto ap = act.m2v_p + k;
            const auto wp = w.m2v_p + (k * w.m2v_s1 + n);
            if constexpr (all_tg)
              m2v_cm16_mma_tg(ap, la, wp, lw, 0u);
            else
              m2v_cm16_mma(ap, la, wp, lw, 0u);
          }
          if constexpr (all_tg)
            m2v_cm16_store_tg(dp, ld);
          else
            m2v_cm16_store(dp, ld);
        }
        return;
      }
    }
#endif
    // Scalar 1x1: each lane owns a strided subset of the spatial x Cout outputs. Other kernel
    // sizes are not this path (no im2col gather). A non-1x1 descriptor does not write.
    if (!contract) return;
    const int rows = 16; // the cooperative tile the lowering and the scalar path both cover
    // every lane of every simdgroup in the scope has its own outputs, so an accumulate adds once
    const int lanes = m2v_scope_lanes<SCOPE>::v;
    const int lane = (int)get_sub_group_local_id() +
                     M2V_SUBGROUP * ((int)get_sub_group_id() % m2v_scope_lanes<SCOPE>::n);
    for (int i = lane; i < rows * cout; i += lanes) {
      const int r = i / cout, c = i % cout;
      float sum = acc ? (float)dst.m2v_at(c, r) : 0.0f;
      for (int k = 0; k < cin; k++) sum = ::fma(act.m2v_at(k, r), w.m2v_at(c, k), sum);
      dst.m2v_p[c * dst.m2v_s0 + r * dst.m2v_s1] = (typename Dst::m2v_elem)sum;
    }
  }
};

}  // namespace tensor_ops
}  // namespace mpp

// Apple declares these in metal (metal_tensor), not under mpp. cholesky_mpp finds them
// through `using namespace metal`. The definitions stay in mpp::tensor_ops; these are
// the same entities, so a file that also opens tensor_ops does not get an ambiguous lookup.
namespace metal {
using mpp::tensor_ops::tensor_inline;
using mpp::tensor_ops::dextents;
using mpp::tensor_ops::extents;
using mpp::tensor_ops::tensor;
}
