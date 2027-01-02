#!/usr/bin/env python3
"""MLX's reduction kernels, run on this machine by whole threadgroups and compared with NumPy in every bit.

The runtime is the one of test_mlx_nax.py. The buffers and threadgroup sizes are those of MLX's dispatch code
(mlx/backend/metal/reduce.cpp). The inputs are small whole numbers, so every partial result is exact in every type and the order
in which the lanes combine them cannot matter: a difference means a wrong element. A separate half-column case checks NaNs.

Tools and MLX_SRC as in test_mlx_elementwise.py; a missing one skips, or fails when M2V_REQUIRE_E2E is set.
"""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import test_mlx_nax as nax

base, np, ceil = nax.base, nax.np, nax.ceil

REDUCE = {"sum": lambda x, axis: x.sum(axis), "prod": lambda x, axis: x.prod(axis), "min": lambda x, axis: x.min(axis),
          "max": lambda x, axis: x.max(axis), "and": lambda x, axis: x.astype(bool).all(axis), "or": lambda x, axis: x.astype(bool).any(axis)}
STORED = {"bool_": np.uint8, "bfloat16": np.uint16}


def result_type(op, t):
    """MLX sums and multiplies the small integers in 32 bits, and gives a bool for and/or."""
    if op in ("and", "or"):
        return "bool_"
    return "int32" if op in ("sum", "prod") and t in ("bool_", "int8", "uint8", "int16", "uint16") else t


def array(x, t):
    """Whole numbers to the raw array of a type; integers wrap."""
    if t.endswith(("float16", "float32")):
        return nax.store(x, t)
    return np.ascontiguousarray(np.asarray(x) != 0 if t == "bool_" else x).astype(STORED.get(t, t))


def sample(op, t, shape):
    """Values whose every partial result fits the type exactly: few non-zero terms of a sum, few factors other than 1 or -1."""
    rng = np.random.default_rng(len(t) * 1000 + sum(shape))
    unsigned = t.startswith("u") or t == "bool_"
    if op == "sum":
        return rng.integers(0 if unsigned else -1, 2, shape)
    if op == "prod":
        x = np.where(rng.random(shape) < 0.5, 1, 1 if unsigned else -1)
        # A factor of 2 is exact in every type the kernel runs: without one, a prod only ever multiplies units.
        return np.where(rng.random(shape) < 2 / shape[-1], 2, x)
    if op in ("and", "or"):  # a few elements decide some of the results
        return np.where(rng.random(shape) < 0.01, op == "or", op == "and").astype(np.int64)
    if t == "uint64":
        return rng.integers(0, 2**64, shape, dtype=np.uint64)
    if "int" in t:
        # min/max order over each integer type's whole range: a kernel that truncates or flips the
        # sign only shows it near the extremes, and a range of [-100, 100] never reaches one.
        info = np.iinfo(t)
        return rng.integers(info.min, info.max, shape, dtype=t)
    return rng.integers(0 if unsigned else -100, 101, shape)


def i64(*x):
    return np.array(x or (0,), np.int64)


def i32(*x):
    return np.array(x or (0,), np.int32)


def small_row_grid(reductions, width, outputs, size):
    """Mirror row_reduce_small in MLX's reduce.cpp, rounding each-lane dispatch to whole groups."""
    if reductions <= 8 or (reductions < 32 and width <= 8):
        return (ceil(outputs, size), 1, 1)
    return (1, outputs, 1)


class Rewrites(unittest.TestCase):
    """The source and IR rewrites of sweep/m2v_sweep.py that these kernels need, on text. Needs no tools."""

    def test_a_vector_declared_with_arguments(self):
        rewrite = base.m2v_sweep.vec_declarations
        self.assertEqual(rewrite("  short2 offset((lid % n) * m, lid / n);\n  const int2 o(0, c_row);\n  short2 p(a * b, c);"),
                         "  short2 offset = short2((lid % n) * m, lid / n);\n  const int2 o = int2(0, c_row);\n  short2 p = short2(a * b, c);")
        for same in ("float2 f(float x, float y);", "float2 g(thread T* p);", "float2 h(float2, int);", "float2 k();", "float2 l(Foo x);", "  return int2(a, b);"):
            self.assertEqual(rewrite(same), same)

    def test_the_thread_pointer_takes_no_part_in_the_deduction(self):
        rewrite = base.m2v_sweep.wrapped_deduction
        self.assertEqual(rewrite("f(\n    device mlx_atomic<T>* object,\n    thread T* expected,\n    T val)"),
                         "f(\n    device mlx_atomic<T>* object,\n    thread typename metal::no_deduce<T>::type* expected,\n    T val)")
        self.assertEqual(rewrite("f(device box<U>* object, thread T* expected)"), "f(device box<U>* object, thread T* expected)")

    def test_a_hoisted_array_keeps_its_size(self):
        resolve = base.m2v_sweep.local_constants_in
        self.assertEqual(resolve("[32 * n_reads]", "constexpr int n_reads = 4;"), "[32 * (4)]")
        self.assertEqual(resolve("[b]", "constexpr int a = 2; constexpr short b = a * 8;"), "[((2) * 8)]")
        self.assertEqual(resolve("[N]", "int N = 4;"), "[N]")

    def test_only_the_row_helper_indexes_from_a_shared_base(self):
        other = "U load(const device T** inputs, int i, int j) { return cast_to<U>(inputs[j][i]); }"
        helper = """METAL_FUNC void per_thread_row_reduce(
    thread U totals[N_WRITES],
    const device T* inputs[N_WRITES],
    int blocks, int i, int j) {
  totals[j] = cast_to<U>(inputs[j][i]);
}"""
        lowered = base.m2v_sweep.row_reduce_offset_arrays(helper + "\n" + other)
        self.assertNotIn("T* inputs[N_WRITES]", lowered)
        self.assertIn("cast_to<U>(in[inputs[j] + i])", lowered)
        self.assertIn(other, lowered)

    def test_row_offsets_have_one_entry_per_write_not_per_read(self):
        src = """METAL_FUNC void per_thread_row_reduce(
    thread U totals[N_WRITES],
    const device T* in,
    const constant size_t& reduction_size,
    int blocks, int extra, uint lsize_x, uint lid_x) {
  const device T* inputs[N_WRITES];
  inputs[0] = in + lid_x * N_READS;
  for (int i = 1; i < N_READS; i++) {
    inputs[i] = inputs[i - 1] + reduction_size;
  }
  per_thread_row_reduce<T, U, Op, N_READS, N_WRITES>(
      totals, inputs, blocks, extra, lsize_x, lid_x);
}"""
        lowered = base.m2v_sweep.row_reduce_offset_arrays(src)
        self.assertIn("int64_t inputs[N_WRITES]", lowered)
        self.assertIn("i < N_WRITES", lowered)
        self.assertIn("i < rows ? inputs[i - 1] + int64_t(reduction_size) : inputs[0]", lowered)
        self.assertIn("totals, in, inputs, blocks", lowered)
        self.assertEqual(base.m2v_sweep.row_reduce_offset_arrays(lowered), lowered)

    def test_simple_row_tail_before_and_after_template_binding(self):
        src = """template <typename T, int N_WRITES = REDUCE_N_WRITES>
[[kernel]] void row_reduce_simple() {
  IdxT out_idx = N_WRITES * (gid.y + gsize.y * IdxT(gid.z));
  if (out_idx + N_WRITES > out_size) {
    out_idx = out_size - N_WRITES;
  }
  per_thread_row_reduce<T, U, Op, N_READS, N_WRITES>(
      totals, in, reduction_size, blocks, extra, lsize.x, lid.x);
  if (lid.x == 0) {
    for (int i = 0; i < N_WRITES; i++) {
      out[i] = totals[i];
    }
  }
}"""
        sweep = base.m2v_sweep
        entry, = sweep.find_entries(src)
        bound, _, _ = sweep.build_source(src, src, entry, "row_reduce_simple_minfloat16", "half")
        for body, width in ((src, "N_WRITES"), (bound, "REDUCE_N_WRITES")):
            with self.subTest(width=width):
                lowered = sweep.row_reduce_offset_arrays("const device T* inputs[N_WRITES];\n" + body)
                self.assertNotIn("out_idx = out_size -", lowered)
                self.assertIn("if (out_idx >= out_size) return;", lowered)
                self.assertIn("totals, in, reduction_size, out_size - out_idx, blocks, extra", lowered)
                self.assertIn(f"i < {width} && out_idx + i < out_size; i++) {{\n      out[i] = totals[i];", lowered)

    def test_only_a_single_write_can_use_one_row_offset(self):
        call = """    per_thread_row_reduce<T, U, Op, N_READS, 1>(
        &row_total, &row, blocks, extra, lsize.x, lid.x);"""
        src = "const device T* inputs[N_WRITES];\n" + call
        rewrite = base.m2v_sweep.row_reduce_offset_arrays
        self.assertIn("&row_total, row, m2v_row_off,", rewrite(src))
        wider = src.replace("N_READS, 1>", "N_READS, 4>")
        self.assertEqual(rewrite(wider), wider)

    def test_recursion_is_seen(self):
        calls = base.m2v_sweep.calls_itself
        f = 'define spir_func void @{0}(i32 %0) {{\n  call spir_func void @{1}(i32 %0)\n  ret void\n}}\n'
        self.assertTrue(calls(f.format("next", "next")))
        self.assertTrue(calls(f.format("a", "b") + f.format('"x$_0"', '"x$_0"')))
        self.assertFalse(calls(f.format("a", "b") + f.format("b", "a2")))


class Reference(unittest.TestCase):
    def test_small_row_grid_follows_both_dispatch_cutoffs(self):
        for reductions, width in ((8, 9), (9, 8), (31, 8)):
            self.assertEqual(small_row_grid(reductions, width, 33, 32), (2, 1, 1))
        for reductions, width in ((9, 9), (32, 8)):
            self.assertEqual(small_row_grid(reductions, width, 33, 32), (1, 33, 1))

    def test_uint64_min_and_max_across_the_high_bit(self):
        x = np.array([[0, 2**64 - 1], [2**63, 2**63 - 1]], dtype=np.uint64)
        reduce = Reduce().reduced
        np.testing.assert_array_equal(
            reduce(x, "min", "uint64", 1), np.array([0, 2**63 - 1], dtype=np.uint64)
        )
        np.testing.assert_array_equal(
            reduce(x, "max", "uint64", 1), np.array([2**64 - 1, 2**63], dtype=np.uint64)
        )

    def test_unwritten_boolean_output_cannot_pass_for_true(self):
        reduction = Reduce()
        got = reduction.output(1, "bool_")
        with self.assertRaisesRegex(AssertionError, "1 of 1 differ"):
            reduction.equal(got, [True], "bool_")
        got[0] = 1
        reduction.equal(got, [True], "bool_")

    def test_two_pass_guard_detects_uniform_overwrite(self):
        reduction = Reduce()

        def check(_source, cases):
            _, case = next((name, body) for name, body in cases if name.startswith("col_reduce_2pass") and name.endswith("float32"))

            def write_past_output(_grid, _size, *, out, **inputs):
                outer, rows = map(int, inputs["reduce_shape"])
                m, cols = int(inputs["shape"][0]), int(inputs["reduction_stride"][0])
                x = inputs["in"].reshape(outer, m, rows, cols)
                out[:] = 0
                out[:m * cols] = x.sum(axis=(0, 2)).ravel()

            case(write_past_output)

        reduction.check = check
        with self.assertRaisesRegex(AssertionError, "wrote past its output"):
            reduction.test_columns()

    def test_a_write_before_the_output_is_detected(self):
        reduction = Reduce()
        for t in ("uint8", "bool_", "int64", "float16", "bfloat16"):
            with self.subTest(type=t):
                got = reduction.output(1, t)
                got[0] = 1
                reduction.check_guard(got, 1, t)
                got.base[nax.GUARD - 1] = 1
                with self.assertRaisesRegex(AssertionError, "wrote before its output"):
                    reduction.check_guard(got, 1, t)

    def test_uint64_kernel_fixture_has_values_on_both_sides_of_the_high_bit(self):
        x = sample("max", "uint64", (1, 200))
        self.assertEqual(x.dtype, np.uint64)
        self.assertTrue((x < 2**63).any() and (x >= 2**63).any())

    def test_every_integer_min_fixture_reaches_the_types_extremes(self):
        # A [-100, 100] range never orders near a type's bounds: a kernel that truncates to 32 bits or
        # flips the sign comparison only shows it there.
        for t in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32"):
            with self.subTest(type=t):
                x = sample("min", t, (1, 200))
                info = np.iinfo(t)
                self.assertEqual(x.dtype, np.dtype(t))
                self.assertTrue((x > info.max // 2).any(), t)
                if info.min:
                    self.assertTrue((x < info.min // 2).any(), t)
                else:
                    self.assertTrue((x < info.max // 4).any(), t)

    def test_prod_fixtures_multiply_a_non_unit_factor_on_every_type(self):
        # A prod of only -1/1 exercises no multiplication at all; a factor of 2 is exact in every type.
        for t in ("bool_", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
                  "float16", "float32", "bfloat16"):
            with self.subTest(type=t):
                self.assertTrue((sample("prod", t, (2, 500)) == 2).any(), t)

    def test_the_reference_wraps_wide_products_like_the_kernel(self):
        reduce = Reduce().reduced
        self.assertEqual(reduce(np.array([2] * 64, np.uint64), "prod", "uint64", 0), np.uint64(0))
        self.assertEqual(reduce(np.array([2] * 63, np.int64), "prod", "int64", 0), np.int64(-(2**63)))


class Reduce(base.Kernels):
    FILES = ("reduce",)
    kernel_class = nax.Threadgroups
    test_binary = test_unary = test_copy = test_ternary_and_binary_two = test_strided_shapes = None

    def output(self, n, t):
        """n elements with a guard behind them, as a view into an array that has a guard in front of them too."""
        size = n + 2 * nax.GUARD
        # Use raw bytes for bool: both canonical boolean values must differ from an unwritten output.
        whole = np.full(size, 0xA5, dtype=np.uint8) if t == "bool_" else array(np.full(size, 77), t)
        return whole[nax.GUARD:]

    def check_guard(self, got, n, t):
        blank = self.output(0, t)[0]
        self.assertTrue((got[n:] == blank).all(), "the kernel wrote past its output")
        if got.base is not None:  # a view from output(), not a result this file put together itself
            self.assertTrue((got.base[:nax.GUARD] == blank).all(), "the kernel wrote before its output")

    def equal(self, got, want, t):
        want = array(want, t).ravel()
        self.check_guard(got, len(want), t)
        wrong = np.flatnonzero(got[:len(want)].view(f"u{got.itemsize}") != want.view(f"u{got.itemsize}"))
        self.assertEqual(len(wrong), 0, f"{len(wrong)} of {len(want)} differ, first at {wrong[:4]}: {got[wrong[:4]]} instead of {want[wrong[:4]]}")

    def reduced(self, x, op, t, axis):
        """NumPy's result in the kernel's result type. An integer product may wrap, as in the kernel."""
        dtype = np.float64 if "float" in t else np.uint64 if t == "uint64" else np.int64
        return REDUCE[op](x.astype(dtype), axis)

    def test_all(self):
        def case(op, t, rows, n, last, size):
            def body(kernel):
                x = sample(op, t, (rows, n))
                x = x.ravel()[:(rows - 1) * n + last]
                out = self.output(rows, result_type(op, t))
                kernel((1, rows, 1), size, **{"in": array(x, t), "out": out, "in_size": i64(len(x)), "row_size": i64(n)})
                self.equal(out, [self.reduced(x[r * n:(r + 1) * n], op, t, 0) for r in range(rows)], result_type(op, t))
            return f"all_reduce_{op}{t}", body
        self.check("reduce", [case("sum", "float32", 1, 1000, 1000, 64), case("sum", "int32", 3, 400, 37, 96), case("sum", "uint8", 2, 300, 300, 32),
                              case("sum", "int64", 2, 500, 499, 64), case("sum", "bfloat16", 1, 130, 130, 64), case("prod", "float32", 2, 300, 200, 64),
                              case("prod", "float16", 1, 257, 257, 64), case("prod", "int32", 1, 600, 600, 32), case("min", "float32", 2, 333, 332, 64),
                              case("max", "int8", 1, 1025, 1025, 64), case("min", "bfloat16", 2, 90, 90, 32), case("max", "uint64", 1, 200, 200, 64),
                              case("and", "bool_", 3, 200, 150, 64), case("or", "bool_", 3, 200, 200, 32),
                              case("min", "int64", 2, 300, 250, 64), case("max", "int64", 2, 300, 250, 64),
                              case("min", "uint64", 1, 200, 200, 64), case("prod", "int8", 2, 200, 150, 64),
                              case("prod", "uint64", 2, 100, 90, 64),
                              # edges the list never touches: a tail row of one element, and a row_size of
                              # one, where every row reduces to itself
                              case("max", "bfloat16", 3, 130, 1, 64), case("min", "int32", 2, 1, 1, 32)])

    def test_rows(self):
        def simple(op, t, m, k, size):
            def body(kernel):
                x = sample(op, t, (m, k))
                out = self.output(m, result_type(op, t))
                kernel((1, ceil(m, 4), 1), size, **{"in": array(x, t), "out": out, "reduction_size": i64(k), "out_size": i64(m)})
                self.equal(out, self.reduced(x, op, t, 1), result_type(op, t))
            return f"row_reduce_simple_{op}{t}", body

        def nested(kind, op, t, ndims, outer, m, k, size):
            """x (outer[0], m, outer[1:], k): every axis but m is reduced."""
            def body(kernel):
                shape = (outer[0], m, *outer[1:], k)
                x = sample(op, t, shape)
                steps = [int(np.prod(shape[i + 1:])) for i in range(len(shape))]
                out = self.output(m, result_type(op, t))
                reductions = int(np.prod(outer))
                grid = small_row_grid(reductions, k, m, size) if kind == "small" else (1, m, 1)
                kernel(grid, size, **{
                    "in": array(x, t), "out": out, "row_size": i64(k), "non_row_reductions": i64(reductions),
                    "shape": i32(m), "strides": i64(steps[1]), "ndim": i32(1),
                    "reduce_shape": i32(*outer), "reduce_strides": i64(steps[0], *steps[2:-1]), "reduce_ndim": i32(len(outer))})
                self.equal(out, self.reduced(np.moveaxis(x, 1, 0).reshape(m, -1), op, t, 1), result_type(op, t))
            return f"row_reduce_{kind}_{ndims}_reduce_{op}{t}", body
        self.check("reduce", [
            simple("sum", "float32", 34, 300, 64), simple("max", "int8", 33, 130, 32), simple("sum", "bfloat16", 8, 100, 32),
            simple("prod", "int32", 5, 400, 64), nested("looped", "sum", "float32", 1, (3,), 5, 200, 64), nested("looped", "min", "int32", 2, (3, 4), 6, 100, 64),
            nested("looped", "sum", "float16", 5, (3, 2, 2), 4, 90, 32), nested("small", "sum", "float32", 1, (5,), 64, 7, 32),
            nested("small", "max", "bfloat16", 2, (2, 3), 32, 9, 32), nested("small", "sum", "int32", 2, (5, 9), 7, 13, 32),
            nested("small", "or", "bool_", 5, (3, 5, 4), 6, 11, 32),
            # MLX dispatches simple for >=32 rows, but a direct launch must also handle less than one four-row tile.
            simple("min", "float16", 33, 130, 32), simple("max", "uint8", 4, 64, 32), simple("or", "bool_", 34, 65, 64),
            simple("min", "uint8", 1, 64, 32), simple("max", "float16", 2, 257, 32), simple("sum", "int32", 3, 257, 32),
            # Both short rows use one lane per output. At width 9 the ninth reduction switches to a simdgroup.
            nested("small", "max", "int32", 1, (8,), 33, 5, 32), nested("small", "min", "bfloat16", 1, (9,), 33, 5, 32),
            nested("small", "min", "int32", 1, (8,), 1, 9, 32), nested("small", "max", "float16", 1, (9,), 1, 9, 32)])

    def test_half_column_nan(self):
        # The _1 specialization needs one reduction dimension. Three columns also exercise the masked load/store.
        def body(kernel):
            x = np.array([[np.nan, 1, -2], [2, np.nan, 3]], np.float16)
            out = self.output(3, "float16")
            kernel((1, 1, 1), (1, 2), **{
                "in": x, "out": out, "reduction_size": i64(2), "reduction_stride": i64(3),
                "shape": i32(1), "strides": i64(6), "ndim": i32(1),
                "reduce_shape": i32(2), "reduce_strides": i64(3), "reduce_ndim": i32(1), "non_col_reductions": i64(1)})
            self.check_guard(out, 3, "float16")
            self.same_bits(out[:3], x.max(axis=0), "float16")
        self.check("reduce", [("col_reduce_small_1_reduce_maxfloat16", body)])

    def test_columns(self):
        def case(kind, op, t, ndims, outer, m, r, s):
            """x (outer[0], m, outer[1:], r, s): every axis but m and s is reduced; r rows of s columns are contiguous."""
            def body(kernel):
                shape = (outer[0], m, *outer[1:], r, s)
                x = sample(op, t, shape)
                steps = [int(np.prod(shape[i + 1:])) for i in range(len(shape))]
                rt, rows = result_type(op, t), int(np.prod(outer)) * r
                args = {"in": array(x, t), "reduction_size": i64(r), "reduction_stride": i64(s), "shape": i32(m), "strides": i64(steps[1]),
                        "ndim": i32(1), "reduce_shape": i32(*outer, r), "reduce_strides": i64(steps[0], *steps[2:-1]),
                        "reduce_ndim": i32(len(outer) + 1), "non_col_reductions": i64(int(np.prod(outer)))}
                want = self.reduced(np.moveaxis(x, 1, 0).reshape(m, rows, s), op, t, 1)
                if kind == "small":
                    tx = min(ceil(s, 4), 32)
                    out = self.output(m * s, rt)
                    kernel((ceil(ceil(s, 4), tx), m, 1), (tx, min(8, rows)), out=out, **args)
                elif kind == "looped":
                    out = self.output(m * s, rt)
                    kernel((ceil(s, 32), m, 1), 256, out=out, **args)
                else:  # 32 partial results per output, which MLX then reduces with col_reduce_looped
                    part = self.output(32 * m * s, rt)
                    grid, size = ((ceil(s, 32), m, 32), 256) if kind == "2pass" else ((m, 1, 32), (s, min(32, ceil(rows, 32))))
                    kernel(grid, size, out=part, out_size=i64(m * s if kind == "longcolumn" else m), **args)
                    self.check_guard(part, 32 * m * s, rt)
                    exact = part[:32 * m * s] if rt != "bfloat16" else (part[:32 * m * s].astype(np.uint32) << 16).view(np.float32)
                    out = array(self.reduced(exact.reshape(32, m * s), op, rt, 0), rt)
                self.equal(out, want, rt)
            return f"col_reduce_{kind}_{ndims}{'_32_32' if kind in ('looped', '2pass') else ''}_reduce_{op}{t}", body
        self.check("reduce", [
            # 8 lanes step through 3 rows and then 5 blocks of them: LoopedElemToLoc::next calls itself.
            # 254 columns fill two groups of 32 lanes. In a group that is not full the kernel lets the idle lanes return before the barrier
            # the others wait at; Vulkan does not define that, and the runtime here reports it as a deadlock.
            case("small", "sum", "float32", 2, (5,), 3, 3, 10), case("small", "min", "int32", 2, (4,), 2, 5, 254), case("small", "sum", "uint8", 5, (3, 2), 2, 4, 9),
            case("small", "and", "bool_", 2, (5,), 3, 6, 8),
            case("looped", "sum", "float32", 2, (3,), 2, 50, 40), case("looped", "or", "bool_", 2, (3,), 2, 40, 33), case("looped", "max", "bfloat16", 5, (2, 3), 2, 11, 32),
            case("longcolumn", "sum", "int32", 2, (4,), 3, 300, 6), case("longcolumn", "max", "float32", 2, (2,), 2, 600, 31),
            case("2pass", "sum", "float32", 2, (3,), 2, 100, 40), case("2pass", "sum", "bfloat16", 2, (2,), 1, 150, 32),
            # a column block narrower than the four-lane minimum (tx becomes 1), fewer rows than the
            # 8 the kernel packs per lane, a single reduction row, longcolumn with fewer than 32
            # row blocks, and a 2pass bool result
            case("small", "max", "float16", 2, (2,), 4, 2, 3), case("small", "min", "float16", 2, (5,), 3, 1, 10),
            case("longcolumn", "min", "int32", 2, (2,), 3, 1, 32), case("2pass", "or", "bool_", 2, (3,), 2, 100, 40)])


if __name__ == "__main__":
    unittest.main()
