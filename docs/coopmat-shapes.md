# Cooperative matrix shapes on honeykrisp (G13C, fork ICD)

Printed by `probes/coopmat-props.c` (subgroup scope, no saturating accumulate):

| M x N x K | A | B | C / result |
|---|---|---|---|
| 8x8x8 | f32 | f32 | f32 |
| 8x8x8 | f16 | f16 | f32 |
| 8x8x8 | bf16 | bf16 | f32 |
| 8x8x8 | f16 | f16 | f16 |
| 16x16x16 | f32 | f32 | f32 |
| 16x16x16 | f16 | f16 | f32 |
| 16x16x16 | bf16 | bf16 | f32 |
| 16x16x16 | f16 | f16 | f16 |

The translator currently emits only the 8x8x8 f32 shape (`m2v_mma_f32`); half and bfloat inputs are widened to f32 first.
The f16 and bf16 inputs with f32 accumulate are the shapes a half or bfloat `simdgroup_matrix` would use. They have not been
measured against the f32 path yet.

## Half inputs measured (G13C, 8x8x8 f16/f16/f32, register-tiled, one ticket)

`m2v_mma_f16` (clspv-patches/apply-coopmat-f16.py, shim overload behind `-DM2V_F16_COOPMAT`) lowers half A and B with an f32
accumulator. Output matches an f64 reference on the half-rounded inputs to 1.3e-6 (max relative error). Speed against the same kernel
with f32 inputs, 1024^3:

| tiling | half A/B | f32 A/B |
|---|---|---|
| 2x2 | 1608 GFLOP/s | 1640 |
| 4x4 | 4131 | 4262 |

No speed gain on G13C: the kernel is bound by the matrix path, not by operand loads. The value of the half path is that half buffers
are consumed without widening, which halves operand memory.

Same ticket on the other two chips (1024^3, 8x8x8 f16/f16/f32 against f32 inputs, correct to 1.3e-6 on all three):

| chip | tiling | half A/B | f32 A/B |
|---|---|---|---|
| G13G (M1) | 2x2 | 560 GFLOP/s | 560 |
| G13G (M1) | 4x4 | 1364 | 1327 |
| G14C (M2 Max) | 2x2 | 2518 | 2436 |
| G14C (M2 Max) | 4x4 | 4658 | 4765 |

Half inputs are not faster on any of the three chips.


## matmul2d (mpp::tensor_ops) lowering

`include/MetalPerformancePrimitives/MetalPerformancePrimitives.h` gains a real lowering under
`-DM2V_MPP_COOPMAT` (clspv-patches/apply-coopmat-matmul2d.py): `matmul2d::run` on device or threadgroup
`tensors` calls `m2v_matmul2d_f32` / `m2v_matmul2d_f32_tg` (one `extern "C"` entry point per storage
class — C linkage cannot overload on address space), lowered to
`OpCooperativeMatrixLoad/MulAdd/StoreKHR` on the 16x16x16 f32 tile above. A 16x32x16 descriptor (the
MLX/TensorFold packing) lowers as two 16-wide bands. The transpose flags select the
RowMajor/ColumnMajor layout operand — a constant instruction, so the flags word must fold at compile
time — strides pass through (dynamic ids validate). Accumulate mode loads C from the destination;
multiply mode feeds OpConstantNull. Only packed storage (innermost extent stride 1) takes the builtin;
other strides keep the per-lane fp32 emulation. A `matmul2d::run` destination tensor now writes through
the mpp fragment layout, the same elements the cooperative-tensor path would scatter.

tools/m2v_coopmat.py emits the same instruction pattern as a standalone module;
tools/tests/test_coopmat_matmul2d.py runs spirv-val (vulkan1.3) and spirv-dis/spirv-as round-trips over
the eight flag/shape combinations. spirv-val cleanness is compiler-side evidence; no device run is
claimed for the lowered path.

## matmul2d with a bias/activation epilogue

`matmul2d::m2v_run_epilogue(a, b, d, bias, post)` computes `D = post(op(A) * op(B) (+ D) + bias)`. It is a
metal2vk extension, not an Apple API: a kernel has to call it. `bias` points to N values, one per column, or
is `m2v_epilogue::no_bias{}`. `post` is any `float -> float` functor; `identity`, `relu`, `silu` and `sigmoid`
are provided, the last two in the `exp(-|x|)` form the Qwen4 and Llama kernels use.

Under `-DM2V_MPP_COOPMAT` it lowers to the `m2v_cm16_*` tile builtins
(clspv-patches/apply-coopmat-epilogue.py). Each 16x16 tile stays in one cooperative matrix from the first
multiply to the store:

| step | SPIR-V |
|---|---|
| start | `OpConstantNull`, or `OpCooperativeMatrixLoadKHR` from D when accumulating |
| each 16-wide K block | two loads and `OpCooperativeMatrixMulAddKHR` |
| bias | `OpCooperativeMatrixLoadKHR`, RowMajor with stride 0, then `OpFAdd` |
| activation | a loop to `OpCooperativeMatrixLengthKHR` over the components of a Function variable |
| end | `OpCooperativeMatrixStoreKHR` |

The bias is added as a matrix because which (row, column) a component index names is implementation-defined.
The activation can run per component because it does not depend on the position.

The path takes f32 operands, all device or all threadgroup, with innermost stride 1 and M, N and K in
multiples of 16. With `execution_simdgroups<N>` each simdgroup owns whole tiles: 16-row slabs when M has one
per simdgroup, 16-column bands otherwise. Anything else runs the per-lane emulation, in the same order:
accumulate over K, add the bias, apply `post`.

Not covered: half and bfloat operands and a K known only at run time. Those run the per-lane emulation here; with a
cooperative-tensor destination, bfloat operands and a run-time K do take a matrix path (next section).

tools/tests/test_coopmat_epilogue.py validates every emitted combination, executes the modules in a small
interpreter, runs both shim paths on the CPU against a reference, and compiles `cases/coopmat_epilogue.cl`
through the patched clspv. No device run and no speed claim.

## matmul2d into a cooperative tensor: bfloat operands and a run-time K

This is what TensorFold's `qwen4/bf16_nax.metal` calls: bfloat tensors, `dynamic_length_v<int>` as K, a 64x64 or
64x128 tile over four simdgroups, and `get_destination_cooperative_tensor`, whose elements each lane then reads by
index. Under `-DM2V_MPP_COOPMAT` its five kernels lower to cooperative matrices with the source unchanged.

K comes from the operands when the descriptor leaves it dynamic (`dynamic_length_v<int>` or `int(dynamic_extent)`):
the inner extent of A, or of B when A is a cooperative tensor. This holds on every path, with or without the flag.
A slice with static extents, `x.slice<64, 16>(k0, 0)`, has those extents, so a kernel that walks K in blocks multiplies
one block per call; `dynamic_extent` in a position keeps what is left of that axis.

For tensor operands that are both f32 or both bfloat, in the same kind of memory with innermost stride 1, each
simdgroup computes the 16x16 tiles of its own band (clspv-patches/apply-coopmat-bf16-tile.py):

| step | SPIR-V |
|---|---|
| each whole 16-wide K block | two loads (`BFloat16KHR` components for bfloat) and `OpCooperativeMatrixMulAddKHR` into the f32 tile |
| to the lanes | `OpCooperativeMatrixStoreKHR` to a Workgroup array, a subgroup barrier, `OpLoad` per element |
| the rest of K | per lane, added to the element |

The tile goes through memory because a kernel asks `get_multidimensional_index` which row and column an element is,
and the mapping of a cooperative matrix's components to invocations is implementation-dependent. The store carries
`MakePointerAvailable` and the loads `MakePointerVisible`, both at Subgroup scope: under the Vulkan memory model a
barrier alone does not make the store visible to another invocation. The array has one 1 KiB tile per simdgroup.

These stay on the per-lane path, with the same results:

- a tile that crosses the edge of A or B (it reads nothing past the edge), and any tile when K < 16;
- every tile when the threadgroup is not exactly the op's simdgroups, since each needs its own part of the array;
- half, int8 and cooperative-tensor operands, and bfloat on clang < 20, where the shim's bfloat is a struct.

A kernel behind `#if __METAL_VERSION__ >= 400` needs `M2V_DEFS="-D__METAL_VERSION__=400 -DM2V_MPP_COOPMAT"`; without
the version the sweep and `tools/m2v-compile` see no entry point in it. The modules need the
`shaderBFloat16CooperativeMatrix` feature. Checking and reflecting them needs SPIRV-Tools 2025.2 or later, which is newer
than Ubuntu 24.04's package: `SPIRV_VAL` and `SPIRV_DIS` name the tools to use when the ones on `PATH` are older.

tools/tests/test_coopmat_bf16_tile.py runs both paths on the CPU against a reference and compiles
`cases/coopmat_bf16_tile.cl`, which has the structure of the Qwen4 kernel, through the patched clspv. No device run and
no speed claim.

## int8 and uint8 matmul2d into int32

MPPTensorOpsMatMul2d.h lists three combinations of 8-bit or narrower integers this shim has types for: `int8 x int8`,
`uint8 x uint8` and `uint8 x uint4b`, all into `int32_t`. For an `int32_t` destination `matmul2d::run` accumulates in 32-bit
integers, modulo 2^32. It used to accumulate in fp32, which is exact only up to 2^24: K = 1024 products of -128 x -128 reach
that, and an accumulator loaded from D can start above it. Any other integer combination (mixed signs, a `uint` or 8-bit
destination, a float source into `int32_t`) is a compile error, as in Metal.

That holds on every device. `-DM2V_MPP_COOPMAT_I8` adds a cooperative-matrix path, the `m2v_cm16i_*` tile builtins
(clspv-patches/apply-coopmat-int8.py): 16x16x16 tiles with 8-bit A and B and an i32 accumulator.

| step | SPIR-V |
|---|---|
| start | `OpConstantNull`, or `OpCooperativeMatrixLoadKHR` from D when accumulating |
| each 16-wide K block | two loads and `OpCooperativeMatrixMulAddKHR` with the signedness operands |
| end | `OpCooperativeMatrixStoreKHR` |

clspv's integer types carry no sign, so the multiply names the signed operands: A, B, C and the result for `int8`, C and the
result for `uint8`. `spirv-val` accepts any combination of these bits, and a missing one reads -1 as 255. The tests therefore
check the bits and execute the emitted modules. `SaturatingAccumulation` is not set.

**This path has its own switch because no chip in the tables above lists an 8-bit shape.** A pipeline that uses it needs a device
whose `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` reports 16x16x16 SINT8/SINT8/SINT32 (or UINT8/UINT8/SINT32) at subgroup
scope (`probes/coopmat-props.c` prints them), with `shaderInt8` and `storageBuffer8BitAccess` enabled.

The path takes 8-bit tensors, all device or all threadgroup, with innermost stride 1 and M, N and K in multiples of 16. K
has to be in the descriptor; a K known only at run time takes the per-lane integer path.
`uint4b_format` operands (there is no 4-bit component type), cooperative tensors and other shapes take the per-lane integer path.

`cooperative_tensor::get_multidimensional_index(i)` returns (column, row) of a thread's i-th element, computed from the lane
number. A cooperative matrix has no equivalent: the extension leaves the order of its components to the implementation. A kernel
that needs positions must therefore use a cooperative-tensor destination. For f32 and bfloat operands the tiles of such a
destination can still be multiplied as matrices, because they reach the lanes through memory (previous section). For 8-bit
operands it stays per lane.

tools/tests/test_coopmat_int8.py validates and executes every emitted combination, runs both shim paths on the CPU against exact
integers, checks which type combinations compile, and compiles `cases/coopmat_int8.cl` through the patched clspv.
tools/tests/test_multidimensional_index.py checks the index on every tile shape. No device run and no speed claim.

## convolution2d (1x1) lowering

`convolution2d` is the next Metal 4 NAX op after `matmul2d`. A 1x1, stride-1, dilation-1, groups-1
f32 convolution is the same 16x16x16 tile: 16 spatial rows of Cin (NHWC, C innermost) times
Cin x Cout weights (HWIO, H = W = 1) into 16 spatial rows of Cout. `tools/m2v_conv2d.py` emits that
module. Cin and Cout of 32 are a K band and an N band: each extra 16 input channels is another
`OpCooperativeMatrixMulAddKHR` into the running accumulator, and each extra 16 output channels is
another store. Later K bands accumulate the previous band's result, so a multiply-mode descriptor
does not reload D on the second K band.

`SPV_KHR_cooperative_matrix` has no element insert, so a gathered im2col tile (Kh or Kw other than 1)
is not this module. The shim keeps those descriptors on the scalar path, which itself only writes
the 1x1 case. No device run is claimed.

`convolution2d::run` takes Cin and Cout from the row length (`extent[0]`) of the activation and the
destination, not from a stride: the weight's row stride is Cout, and any padded view's stride is
neither. It covers 16 spatial rows. Cin and Cout of 16 or 32 on f32 operands take the `m2v_cm16_*` tile
builtins; other channel counts and types take the scalar path. As in the standalone module, each output
tile stays in one cooperative matrix across the K bands and is stored once. Storing D and loading it back
for the next band would race: which invocation accesses an element is implementation-dependent.

tools/tests/test_coopmat_conv2d.py runs the emitted modules in the interpreter of
test_coopmat_epilogue.py, runs both shim paths on the CPU with Cin != Cout and padded rows, and
compiles `cases/coopmat_conv2d.cl` through the patched clspv.
