#!/usr/bin/env python3
"""m2v-coopmat: emit the SPIR-V lowering contract for Metal 4 mpp::tensor_ops::matmul2d.

    python3 tools/m2v_coopmat.py --out FILE.spv [--n 16|32] [--ta] [--tb] [--multiply]

The module is a GLCompute kernel (LocalSize 32, one simdgroup) computing D = A*B (+D) for a matmul2d
descriptor through SPV_KHR_cooperative_matrix (Vulkan VK_KHR_cooperative_matrix), exactly the instruction
pattern the patched clspv emits for the m2v_matmul2d_f32 builtin (clspv-patches/apply-coopmat-matmul2d.py):

  OpTypeCooperativeMatrixKHR f32 Subgroup 16x16, uses A / B / Accumulator
  OpCooperativeMatrixLoadKHR   A (RowMajor, or ColumnMajor when --ta), stride K or M
  OpCooperativeMatrixLoadKHR   B per 16-wide band (RowMajor, or ColumnMajor when --tb), stride N or K
  OpCooperativeMatrixLoadKHR   C when accumulating, else OpConstantNull
  OpCooperativeMatrixMulAddKHR per band
  OpCooperativeMatrixStoreKHR  D band, RowMajor stride N

The layout operand must be a 32-bit integer constant (spirv-val rejects a dynamic id); strides may be any
id. The memory model is Logical Vulkan with the VulkanMemoryModel capability, required once
CooperativeMatrixKHR is declared. Scope is Subgroup: every lane of the 32-lane group must execute the op,
matching the mpp::tensor_ops cooperative contract.

A, B and D are three storage buffers, row-major dense (A MxK, B KxN, D MxN); transpose flags select the
ColumnMajor layout operand. The 16x16x16 f32 tile is the shape docs/coopmat-shapes.md lists for every
measured chip; an N of 32 (the MLX/TensorFold packing) lowers as two bands, the same decomposition the
shim's band loop emits. Emitting a module and validating it is compiler-side evidence only: it says the
lowering produces valid SPV_KHR_cooperative_matrix SPIR-V, nothing about runtime speed.

Env: SPIRV_VAL / SPIRV_DIS locate the validator when the test suite runs it.
"""
import argparse
import struct
import sys

# SPIR-V core words used below (unified1 grammar).
OpCapability, OpExtension, OpMemoryModel = 17, 10, 14
OpEntryPoint, OpExecutionMode, OpDecorate, OpMemberDecorate = 15, 16, 71, 72
OpTypeVoid, OpTypeInt, OpTypeFloat = 19, 21, 22
OpTypeRuntimeArray, OpTypeStruct, OpTypePointer, OpTypeFunction = 29, 30, 32, 33
OpConstant, OpConstantNull, OpVariable = 43, 46, 59
OpAccessChain, OpLoad, OpStore, OpFunction, OpLabel = 65, 61, 62, 54, 248
OpReturn, OpFunctionEnd = 253, 56
# SPV_KHR_cooperative_matrix (opcode reservation 4430-4469).
OpTypeCooperativeMatrixKHR = 4456
OpCooperativeMatrixLoadKHR = 4457
OpCooperativeMatrixStoreKHR = 4458
OpCooperativeMatrixMulAddKHR = 4459

CAPABILITY = {"Shader": 1, "VulkanMemoryModel": 5345, "CooperativeMatrixKHR": 6022}
SCOPE_SUBGROUP = 3
ROW_MAJOR, COLUMN_MAJOR = 0, 1
USE_A, USE_B, USE_C = 0, 1, 2


def enc_str(s):
    """A literal string as 32-bit words, NUL-terminated and padded."""
    b = s.encode() + b"\0"
    b += b"\0" * (-len(b) % 4)
    return [w[0] for w in struct.iter_unpack("<I", b)]


def inst(op, *ops):
    return [len(ops) + 1 << 16 | op, *ops]


def emit(m=16, n=16, k=16, transpose_a=False, transpose_b=False, accumulate=True):
    """A complete SPIR-V module as bytes: GLCompute D = A*B (+D) through cooperative matrices.

    The tile is 16x16x16 f32; n must be 16 or 32 (each extra 16 columns are one more MulAdd band, the
    decomposition the shim's execution_simdgroup band loop emits). transpose_* select the ColumnMajorKHR
    layout operand (matmul2d's transpose flags describe the stored orientation); accumulate chooses a C
    load from D (multiply_accumulate) or OpConstantNull (multiply).
    """
    if not (m == 16 and k == 16 and n in (16, 32)):
        raise ValueError("the m2v coopmat lowering covers the 16x16x16 tile; N must be 16 or 32")
    bands = n // 16

    ids = iter(range(1, 1 << 20))

    def nxt():
        return next(ids)

    void, fnty, f32, u32 = nxt(), nxt(), nxt(), nxt()
    arr, buf, pbuf, pf = nxt(), nxt(), nxt(), nxt()
    va, vb, vd = nxt(), nxt(), nxt()
    u0, u3, u16 = nxt(), nxt(), nxt()
    lay_rm, lay_cm = nxt(), nxt()
    use = [nxt() for _ in range(3)]
    s_a = nxt()          # A load stride: RowMajor -> K, ColumnMajor -> M
    s_b = nxt()          # B load stride: RowMajor -> N, ColumnMajor -> K
    s_d = nxt()          # D store stride: RowMajor -> N
    cm = [nxt() for _ in range(3)]
    cnull = nxt()
    main, lbl = nxt(), nxt()
    pa = nxt()
    la = nxt()
    band = [(nxt(), nxt(), nxt(), nxt(), nxt(), nxt(), nxt()) for _ in range(bands)]  # pb, lb, pc, lc, r, od, pd
    offc = [nxt() for _ in range(bands)]  # B band column-offset constants

    words = []
    for cap in ("Shader", "CooperativeMatrixKHR", "VulkanMemoryModel"):
        words += inst(OpCapability, CAPABILITY[cap])
    words += inst(OpExtension, *enc_str("SPV_KHR_cooperative_matrix"))
    words += inst(OpMemoryModel, 0, 3)  # Logical, Vulkan
    ep = inst(OpEntryPoint, 5, main, *enc_str("main"), va, vb, vd)
    words += ep
    words += inst(OpExecutionMode, main, 17, 32, 1, 1)  # LocalSize
    words += inst(OpDecorate, buf, 2)                    # Block
    words += inst(OpDecorate, arr, 6, 4)                 # ArrayStride
    words += inst(OpMemberDecorate, buf, 0, 35, 0)       # Offset 0
    for i, v in enumerate((va, vb, vd)):
        words += inst(OpDecorate, v, 34, 0)              # DescriptorSet 0
        words += inst(OpDecorate, v, 33, i)              # Binding i
    words += inst(OpTypeVoid, void)
    words += inst(OpTypeFunction, fnty, void)
    words += inst(OpTypeFloat, f32, 32)
    words += inst(OpTypeInt, u32, 32, 0)
    words += inst(OpTypeRuntimeArray, arr, f32)
    words += inst(OpTypeStruct, buf, arr)
    words += inst(OpTypePointer, pbuf, 12, buf)  # StorageBuffer
    words += inst(OpTypePointer, pf, 12, f32)
    for v in (va, vb, vd):
        words += inst(OpVariable, pbuf, v, 12)
    words += inst(OpConstant, u32, u0, 0)
    words += inst(OpConstant, u32, u3, 3)
    words += inst(OpConstant, u32, u16, 16)
    words += inst(OpConstant, u32, lay_rm, ROW_MAJOR)
    words += inst(OpConstant, u32, lay_cm, COLUMN_MAJOR)
    for i, u in enumerate(use):
        words += inst(OpConstant, u32, u, i)
    words += inst(OpConstant, u32, s_a, m if transpose_a else k)
    words += inst(OpConstant, u32, s_b, k if transpose_b else n)
    words += inst(OpConstant, u32, s_d, n)
    for i, u in enumerate(use):
        words += inst(OpTypeCooperativeMatrixKHR, cm[i], f32, u3, u16, u16, u)
    words += inst(OpConstantNull, cm[USE_C], cnull)
    # Band offset constants: B's column offset (RowMajor elements, ColumnMajor slabs at pitch K) and D's
    # RowMajor column offset. Constants live in the constants section, before the function.
    for i in range(bands):
        words += inst(OpConstant, u32, offc[i], i * 16 if not transpose_b else i * 16 * k)
    for i in range(bands):
        words += inst(OpConstant, u32, band[i][5], i * 16)
    words += inst(OpFunction, void, main, 0, fnty)
    words += inst(OpLabel, lbl)
    words += inst(OpAccessChain, pf, pa, va, u0, u0)
    words += inst(OpCooperativeMatrixLoadKHR, cm[USE_A], la, pa, lay_cm if transpose_a else lay_rm, s_a)
    for i, (pb, lb, pc, lc, r, od, pd) in enumerate(band):
        words += inst(OpAccessChain, pf, pb, vb, u0, offc[i])
        words += inst(OpCooperativeMatrixLoadKHR, cm[USE_B], lb, pb, lay_cm if transpose_b else lay_rm, s_b)
        csrc = cnull
        if accumulate:
            words += inst(OpAccessChain, pf, pc, vd, u0, od)
            words += inst(OpCooperativeMatrixLoadKHR, cm[USE_C], lc, pc, lay_rm, s_d)
            csrc = lc
        words += inst(OpCooperativeMatrixMulAddKHR, cm[USE_C], r, la, lb, csrc)
        words += inst(OpAccessChain, pf, pd, vd, u0, od)
        words += inst(OpCooperativeMatrixStoreKHR, pd, r, lay_rm, s_d)
    words += [1 << 16 | OpReturn, 1 << 16 | OpFunctionEnd]

    bound = next(ids)
    header = [0x07230203, 0x00010600, 0, bound, 0]
    return struct.pack("<%dI" % (len(header) + len(words)), *header, *words)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=16, choices=(16, 32))
    ap.add_argument("--ta", action="store_true", help="A stored transposed (ColumnMajor load)")
    ap.add_argument("--tb", action="store_true", help="B stored transposed (ColumnMajor load)")
    ap.add_argument("--multiply", action="store_true", help="D = A*B (no accumulate load)")
    a = ap.parse_args()
    blob = emit(n=a.n, transpose_a=a.ta, transpose_b=a.tb, accumulate=not a.multiply)
    with open(a.out, "wb") as f:
        f.write(blob)
    print(a.out, len(blob), "bytes")


if __name__ == "__main__":
    main()
