#!/usr/bin/env python3
"""m2v-coopmat: emit the SPIR-V lowering contract for Metal 4 mpp::tensor_ops::matmul2d.

    python3 tools/m2v_coopmat.py --out FILE.spv [--n 16|32] [--ta] [--tb] [--multiply]
                                 [--bias] [--activation relu|silu|sigmoid]
    python3 tools/m2v_coopmat.py --out FILE.spv --int8 s8|u8 [--n 16|32] [--k 16..] [--ta] [--tb] [--multiply]

The module is a GLCompute kernel (LocalSize 32, one simdgroup) computing D = A*B (+D) for a matmul2d
descriptor through SPV_KHR_cooperative_matrix (Vulkan VK_KHR_cooperative_matrix), exactly the instruction
pattern the patched clspv emits for the m2v_matmul2d_f32 builtin (clspv-patches/apply-coopmat-matmul2d.py):

  OpTypeCooperativeMatrixKHR f32 Subgroup 16x16, uses A / B / Accumulator
  OpCooperativeMatrixLoadKHR   A (RowMajor, or ColumnMajor when --ta), stride K or M
  OpCooperativeMatrixLoadKHR   B per 16-wide band (RowMajor, or ColumnMajor when --tb), stride N or K
  OpCooperativeMatrixLoadKHR   C when accumulating, else OpConstantNull
  OpCooperativeMatrixMulAddKHR per band
  OpCooperativeMatrixStoreKHR  D band, RowMajor stride N

With --bias or --activation the band's result goes through an epilogue before the store, the sequence the patched clspv
emits for the m2v_cm16_* builtins (clspv-patches/apply-coopmat-epilogue.py):

  OpCooperativeMatrixLoadKHR   bias, RowMajor with stride 0: one value per column, broadcast down the rows
  OpFAdd                       result + bias
  OpStore / loop / OpLoad      the activation on each component of a Function variable, up to
                               OpCooperativeMatrixLengthKHR (KHR matrices take no compare, select or ExtInst)

The bias is added as a matrix because which (row, column) a component index names is implementation-defined. bias is a
fourth storage buffer (binding 3, N values).

The layout operand must be a 32-bit integer constant (spirv-val rejects a dynamic id); strides may be any
id. The memory model is Logical Vulkan with the VulkanMemoryModel capability, required once
CooperativeMatrixKHR is declared. Scope is Subgroup: every lane of the 32-lane group must execute the op,
matching the mpp::tensor_ops cooperative contract.

--int8 is int8 x int8 or uint8 x uint8 into int32 (emit_int8), the pattern of the m2v_cm16i_* builtins
(clspv-patches/apply-coopmat-int8.py). K may be any multiple of 16: the tile stays in one matrix across the K blocks. The
integer types carry no sign, so OpCooperativeMatrixMulAddKHR names the signed operands.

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
OpExtInstImport, OpExtInst, OpTypeBool = 11, 12, 20
OpFNegate, OpIAdd, OpFAdd, OpFMul, OpFDiv = 127, 128, 129, 133, 136
OpSelect, OpULessThan, OpFOrdLessThan = 169, 176, 184
OpPhi, OpLoopMerge, OpBranch, OpBranchConditional = 245, 246, 249, 250
GLSL_FABS, GLSL_EXP, GLSL_FMAX = 4, 27, 40
# SPV_KHR_cooperative_matrix (opcode reservation 4430-4469).
OpTypeCooperativeMatrixKHR = 4456
OpCooperativeMatrixLoadKHR = 4457
OpCooperativeMatrixStoreKHR = 4458
OpCooperativeMatrixMulAddKHR = 4459
OpCooperativeMatrixLengthKHR = 4460

CAPABILITY = {"Shader": 1, "VulkanMemoryModel": 5345, "CooperativeMatrixKHR": 6022, "Int8": 39,
              "StorageBuffer8BitAccess": 4448}
# Cooperative Matrix Operands of OpCooperativeMatrixMulAddKHR
SIGNED_A, SIGNED_B, SIGNED_C, SIGNED_RESULT, SATURATING = 1, 2, 4, 8, 16
SCOPE_SUBGROUP = 3
ROW_MAJOR, COLUMN_MAJOR = 0, 1
USE_A, USE_B, USE_C = 0, 1, 2
ACTIVATIONS = ("relu", "silu", "sigmoid")


def enc_str(s):
    """A literal string as 32-bit words, NUL-terminated and padded."""
    b = s.encode() + b"\0"
    b += b"\0" * (-len(b) % 4)
    return [w[0] for w in struct.iter_unpack("<I", b)]


def inst(op, *ops):
    return [len(ops) + 1 << 16 | op, *ops]


def activation_words(kind, x, nxt, f32, boolean, glsl, f0, f1):
    """(instructions, result id) for one component, in the shim's m2v_epilogue form (exp(-|x|) does not overflow)."""
    if kind == "relu":
        r = nxt()
        return inst(OpExtInst, f32, r, glsl, GLSL_FMAX, x, f0), r
    ab, neg, e, lt, den, r = (nxt() for _ in range(6))
    w = inst(OpExtInst, f32, ab, glsl, GLSL_FABS, x)
    w += inst(OpFNegate, f32, neg, ab)
    w += inst(OpExtInst, f32, e, glsl, GLSL_EXP, neg)
    w += inst(OpFOrdLessThan, boolean, lt, x, f0)
    num = nxt()
    if kind == "silu":
        xe = nxt()
        w += inst(OpFMul, f32, xe, x, e)
        w += inst(OpSelect, f32, num, lt, xe, x)
    else:
        w += inst(OpSelect, f32, num, lt, e, f1)
    w += inst(OpFAdd, f32, den, f1, e)
    w += inst(OpFDiv, f32, r, num, den)
    return w, r


def emit(m=16, n=16, k=16, transpose_a=False, transpose_b=False, accumulate=True, bias=False, activation=None):
    """A complete SPIR-V module as bytes: GLCompute D = A*B (+D) through cooperative matrices.

    The tile is 16x16x16 f32; n must be 16 or 32 (each extra 16 columns are one more MulAdd band, the
    decomposition the shim's execution_simdgroup band loop emits). transpose_* select the ColumnMajorKHR
    layout operand (matmul2d's transpose flags describe the stored orientation); accumulate chooses a C
    load from D (multiply_accumulate) or OpConstantNull (multiply). bias adds a fourth buffer of N values, one per
    column, to the product; activation (one of ACTIVATIONS) then runs on every component before the store.
    """
    if activation is not None and activation not in ACTIVATIONS:
        raise ValueError(f"unknown activation {activation!r}; known: {', '.join(ACTIVATIONS)}")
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
    buffers = [va, vb, vd]
    if bias:
        vbias = nxt()
        buffers.append(vbias)
    if activation:
        glsl, boolean, u1, f0, f1, pcm, pfn, tile = (nxt() for _ in range(8))

    words = []
    for cap in ("Shader", "CooperativeMatrixKHR", "VulkanMemoryModel"):
        words += inst(OpCapability, CAPABILITY[cap])
    words += inst(OpExtension, *enc_str("SPV_KHR_cooperative_matrix"))
    if activation:
        words += inst(OpExtInstImport, glsl, *enc_str("GLSL.std.450"))
    words += inst(OpMemoryModel, 0, 3)  # Logical, Vulkan
    ep = inst(OpEntryPoint, 5, main, *enc_str("main"), *buffers)
    words += ep
    words += inst(OpExecutionMode, main, 17, 32, 1, 1)  # LocalSize
    words += inst(OpDecorate, buf, 2)                    # Block
    words += inst(OpDecorate, arr, 6, 4)                 # ArrayStride
    words += inst(OpMemberDecorate, buf, 0, 35, 0)       # Offset 0
    for i, v in enumerate(buffers):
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
    for v in buffers:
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
    if activation:
        words += inst(OpTypeBool, boolean)
        words += inst(OpConstant, u32, u1, 1)
        words += inst(OpConstant, f32, f0, 0)
        words += inst(OpConstant, f32, f1, 0x3F800000)
        words += inst(OpTypePointer, pcm, 7, cm[USE_C])  # Function
        words += inst(OpTypePointer, pfn, 7, f32)
    words += inst(OpFunction, void, main, 0, fnty)
    words += inst(OpLabel, lbl)
    if activation:
        words += inst(OpVariable, pcm, tile, 7)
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
        if bias:
            pbias, lbias, biased = nxt(), nxt(), nxt()
            words += inst(OpAccessChain, pf, pbias, vbias, u0, od)
            words += inst(OpCooperativeMatrixLoadKHR, cm[USE_C], lbias, pbias, lay_rm, u0)  # stride 0: broadcast
            words += inst(OpFAdd, cm[USE_C], biased, r, lbias)
            r = biased
        if activation:
            head, test, body, cont, done = (nxt() for _ in range(5))
            length, idx, more, following, comp, x, result = (nxt() for _ in range(7))
            words += inst(OpStore, tile, r)
            words += inst(OpCooperativeMatrixLengthKHR, u32, length, cm[USE_C])
            words += inst(OpBranch, head)
            words += inst(OpLabel, head)
            words += inst(OpPhi, u32, idx, u0, lbl, following, cont)
            words += inst(OpLoopMerge, done, cont, 0)
            words += inst(OpBranch, test)
            words += inst(OpLabel, test)
            words += inst(OpULessThan, boolean, more, idx, length)
            words += inst(OpBranchConditional, more, body, done)
            words += inst(OpLabel, body)
            words += inst(OpAccessChain, pfn, comp, tile, idx)
            words += inst(OpLoad, f32, x, comp)
            act, y = activation_words(activation, x, nxt, f32, boolean, glsl, f0, f1)
            words += act
            words += inst(OpStore, comp, y)
            words += inst(OpBranch, cont)
            words += inst(OpLabel, cont)
            words += inst(OpIAdd, u32, following, idx, u1)
            words += inst(OpBranch, head)
            words += inst(OpLabel, done)
            words += inst(OpLoad, cm[USE_C], result, tile)
            r, lbl = result, done  # the next band's loop is entered from this block
        words += inst(OpAccessChain, pf, pd, vd, u0, od)
        words += inst(OpCooperativeMatrixStoreKHR, pd, r, lay_rm, s_d)
    words += [1 << 16 | OpReturn, 1 << 16 | OpFunctionEnd]

    bound = next(ids)
    header = [0x07230203, 0x00010600, 0, bound, 0]
    return struct.pack("<%dI" % (len(header) + len(words)), *header, *words)


def emit_int8(n=16, k=16, signed=True, transpose_a=False, transpose_b=False, accumulate=True):
    """A complete SPIR-V module as bytes: GLCompute D = A*B (+D), A 16xK and B KxN in 8-bit integers, D 16xN in int32.

    signed is int8 x int8, otherwise uint8 x uint8: the two 8-bit pairs Metal's matmul2d takes. D is int32_t in both, so the
    accumulator and the result are always signed operands. Nothing saturates: the sum wraps modulo 2^32.
    """
    if n not in (16, 32) or k <= 0 or k % 16:
        raise ValueError("the m2v int8 lowering covers 16x16x16 tiles; N must be 16 or 32 and K a multiple of 16")
    ids = iter(range(1, 1 << 20))

    def nxt():
        return next(ids)

    void, fnty, u8, u32, main_fn, label = (nxt() for _ in range(6))
    va, vb, vd = nxt(), nxt(), nxt()
    decorations, types, consts, known = [], [], [], {}

    def const(value):
        if value not in known:
            known[value] = nxt()
            consts.extend(inst(OpConstant, u32, known[value], value))
        return known[value]

    pointer = {}
    for scalar, size in ((u8, 1), (u32, 4)):
        arr, buf, pbuf, pointer[scalar] = (nxt() for _ in range(4))
        decorations += inst(OpDecorate, arr, 6, size)          # ArrayStride
        decorations += inst(OpDecorate, buf, 2)                # Block
        decorations += inst(OpMemberDecorate, buf, 0, 35, 0)   # Offset 0
        types += inst(OpTypeRuntimeArray, arr, scalar)
        types += inst(OpTypeStruct, buf, arr)
        types += inst(OpTypePointer, pbuf, 12, buf)            # StorageBuffer
        types += inst(OpTypePointer, pointer[scalar], 12, scalar)
        for v in ((va, vb) if scalar == u8 else (vd,)):
            types += inst(OpVariable, pbuf, v, 12)
    for i, v in enumerate((va, vb, vd)):
        decorations += inst(OpDecorate, v, 34, 0)              # DescriptorSet 0
        decorations += inst(OpDecorate, v, 33, i)              # Binding i
    cm = [nxt() for _ in range(3)]
    for use, scalar in ((USE_A, u8), (USE_B, u8), (USE_C, u32)):
        shape = [const(x) for x in (SCOPE_SUBGROUP, 16, 16, use)]
        consts += inst(OpTypeCooperativeMatrixKHR, cm[use], scalar, *shape)
    null = nxt()
    consts += inst(OpConstantNull, cm[USE_C], null)

    body = []

    def load(use, var, at, column_major, stride):
        scalar = u32 if use == USE_C else u8
        ptr, r = nxt(), nxt()
        body.extend(inst(OpAccessChain, pointer[scalar], ptr, var, const(0), const(at)))
        body.extend(inst(OpCooperativeMatrixLoadKHR, cm[use], r, ptr,
                         const(COLUMN_MAJOR if column_major else ROW_MAJOR), const(stride)))
        return r

    operands = SIGNED_C | SIGNED_RESULT | (SIGNED_A | SIGNED_B if signed else 0)
    for col in range(0, n, 16):
        acc = load(USE_C, vd, col, False, n) if accumulate else null
        for i in range(0, k, 16):
            a = load(USE_A, va, i * 16 if transpose_a else i, transpose_a, 16 if transpose_a else k)
            b = load(USE_B, vb, col * k + i if transpose_b else i * n + col, transpose_b, k if transpose_b else n)
            r = nxt()
            body += inst(OpCooperativeMatrixMulAddKHR, cm[USE_C], r, a, b, acc, operands)
            acc = r
        ptr = nxt()
        body += inst(OpAccessChain, pointer[u32], ptr, vd, const(0), const(col))
        body += inst(OpCooperativeMatrixStoreKHR, ptr, acc, const(ROW_MAJOR), const(n))

    words = []
    for cap in ("Shader", "Int8", "StorageBuffer8BitAccess", "CooperativeMatrixKHR", "VulkanMemoryModel"):
        words += inst(OpCapability, CAPABILITY[cap])
    words += inst(OpExtension, *enc_str("SPV_KHR_cooperative_matrix"))
    words += inst(OpMemoryModel, 0, 3)  # Logical, Vulkan
    words += inst(OpEntryPoint, 5, main_fn, *enc_str("main"), va, vb, vd)
    words += inst(OpExecutionMode, main_fn, 17, 32, 1, 1)  # LocalSize
    words += decorations
    words += inst(OpTypeVoid, void) + inst(OpTypeFunction, fnty, void)
    words += inst(OpTypeInt, u8, 8, 0) + inst(OpTypeInt, u32, 32, 0)
    words += types + consts
    words += inst(OpFunction, void, main_fn, 0, fnty) + inst(OpLabel, label) + body
    words += [1 << 16 | OpReturn, 1 << 16 | OpFunctionEnd]
    header = [0x07230203, 0x00010600, 0, next(ids), 0]
    return struct.pack("<%dI" % (len(header) + len(words)), *header, *words)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=16, choices=(16, 32))
    ap.add_argument("--ta", action="store_true", help="A stored transposed (ColumnMajor load)")
    ap.add_argument("--tb", action="store_true", help="B stored transposed (ColumnMajor load)")
    ap.add_argument("--multiply", action="store_true", help="D = A*B (no accumulate load)")
    ap.add_argument("--bias", action="store_true", help="add a fourth buffer of N values, one per column")
    ap.add_argument("--activation", choices=ACTIVATIONS, help="apply this to every element before the store")
    ap.add_argument("--int8", choices=("s8", "u8"), help="8-bit A and B, both signed or both unsigned, into int32")
    ap.add_argument("--k", type=int, default=16, help="with --int8: the inner dimension, a multiple of 16")
    a = ap.parse_args()
    if a.int8:
        if a.bias or a.activation:
            ap.error("--int8 has no epilogue")
        blob = emit_int8(n=a.n, k=a.k, signed=a.int8 == "s8", transpose_a=a.ta, transpose_b=a.tb,
                         accumulate=not a.multiply)
    elif a.k != 16:
        ap.error("--k needs --int8")
    else:
        blob = emit(n=a.n, transpose_a=a.ta, transpose_b=a.tb, accumulate=not a.multiply, bias=a.bias,
                    activation=a.activation)
    with open(a.out, "wb") as f:
        f.write(blob)
    print(a.out, len(blob), "bytes")


if __name__ == "__main__":
    main()
