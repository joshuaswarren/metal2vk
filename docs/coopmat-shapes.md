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

Not covered: half and bfloat operands, a K known only at run time, and cooperative-tensor destinations.
TensorFold's Qwen4 `bf16_nax.metal` uses all three (bfloat operands), so as written it does not take this path.

tools/tests/test_coopmat_epilogue.py validates every emitted combination, executes the modules in a small
interpreter, runs both shim paths on the CPU against a reference, and compiles `cases/coopmat_epilogue.cl`
through the patched clspv. No device run and no speed claim.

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
the 1x1 case. `clspv-patches/apply-coopmat-conv2d.py` lowers `m2v_conv2d_f32` to the same pattern;
flags bit0 is the accumulate load, and the layout operand is the constant RowMajor. No device run
is claimed.

`convolution2d::run` takes Cin and Cout from the row length (`extent[0]`) of the activation and the
destination, not from a stride: the weight's row stride is Cout, and any padded view's stride is
neither. It covers 16 spatial rows. Cin and Cout of 16 or 32 on f32 operands take the builtin; other
channel counts and types take the scalar path. Unlike the standalone module, the shim makes one
builtin call per K band, so a Cin of 32 stores D and loads it again between the two.

tools/tests/test_coopmat_conv2d.py runs the emitted modules in the interpreter of
test_coopmat_epilogue.py, runs both shim paths on the CPU with Cin != Cout and padded rows, and
compiles `cases/coopmat_conv2d.cl` through the patched clspv.
