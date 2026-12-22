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
