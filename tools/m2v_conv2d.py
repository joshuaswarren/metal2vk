#!/usr/bin/env python3
"""m2v-conv2d: emit the SPIR-V lowering contract for Metal 4 mpp::tensor_ops::convolution2d.

    python3 tools/m2v_conv2d.py --out FILE.spv [--cin 16|32] [--cout 16|32] [--multiply]

A 1x1, stride-1, dilation-1, groups-1 f32 convolution is the GEMM the 16x16x16 cooperative-matrix
tile already lowers: 16 spatial rows of Cin (NHWC, C innermost) times Cin x Cout weights (HWIO with
H = W = 1) into 16 spatial rows of Cout. SPV_KHR_cooperative_matrix has no element insert, so a
gathered im2col (Kh or Kw other than 1) is not this module; the shim keeps those on the scalar path.

The module is the same instruction pattern as tools/m2v_coopmat.py, with a K band as well as an N
band: each extra 16 input channels is another OpCooperativeMatrixMulAddKHR into the running
accumulator, and each extra 16 output channels is another band stored to D. Layout operands are
32-bit constants (RowMajor). Memory model Logical Vulkan + VulkanMemoryModel, required once
CooperativeMatrixKHR is declared.

Emitting a module and validating it is compiler-side evidence only: valid SPV_KHR_cooperative_matrix
SPIR-V, nothing about a device or a speed.
"""
import argparse
import struct

OpCapability, OpExtension, OpMemoryModel = 17, 10, 14
OpEntryPoint, OpExecutionMode, OpDecorate, OpMemberDecorate = 15, 16, 71, 72
OpTypeVoid, OpTypeInt, OpTypeFloat = 19, 21, 22
OpTypeRuntimeArray, OpTypeStruct, OpTypePointer, OpTypeFunction = 29, 30, 32, 33
OpConstant, OpConstantNull, OpVariable = 43, 46, 59
OpAccessChain, OpLoad, OpStore, OpFunction, OpLabel = 65, 61, 62, 54, 248
OpReturn, OpFunctionEnd = 253, 56
OpTypeCooperativeMatrixKHR = 4456
OpCooperativeMatrixLoadKHR = 4457
OpCooperativeMatrixStoreKHR = 4458
OpCooperativeMatrixMulAddKHR = 4459

CAPABILITY = {"Shader": 1, "VulkanMemoryModel": 5345, "CooperativeMatrixKHR": 6022}
ROW_MAJOR = 0
USE_A, USE_B, USE_C = 0, 1, 2


def enc_str(s):
    b = s.encode() + b"\0"
    b += b"\0" * (-len(b) % 4)
    return [w[0] for w in struct.iter_unpack("<I", b)]


def inst(op, *ops):
    return [len(ops) + 1 << 16 | op, *ops]


def emit(cin=16, cout=16, accumulate=True):
    """GLCompute SPIR-V: 16 spatial rows, Cin input channels, Cout output channels, 1x1 conv.

    cin and cout must each be 16 or 32. The first K band accumulates from D when accumulate is set,
    otherwise from OpConstantNull; later K bands accumulate the previous band's result.
    """
    if cin not in (16, 32) or cout not in (16, 32):
        raise ValueError("the conv2d coopmat lowering covers Cin and Cout of 16 or 32")
    k_bands, n_bands = cin // 16, cout // 16

    ids = iter(range(1, 1 << 20))

    def nxt():
        return next(ids)

    void, fnty, f32, u32 = nxt(), nxt(), nxt(), nxt()
    arr, buf, pbuf, pf = nxt(), nxt(), nxt(), nxt()
    va, vb, vd = nxt(), nxt(), nxt()
    u0, u3, u16 = nxt(), nxt(), nxt()
    lay_rm = nxt()
    use = [nxt() for _ in range(3)]
    s_a, s_b, s_d = nxt(), nxt(), nxt()
    cm = [nxt() for _ in range(3)]
    cnull = nxt()
    main, lbl = nxt(), nxt()
    # one result id per (k band, n band); the last K band's result is what gets stored
    tile = [[nxt() for _ in range(n_bands)] for _ in range(k_bands)]
    la = [nxt() for _ in range(k_bands)]
    lb = [[nxt() for _ in range(n_bands)] for _ in range(k_bands)]
    pa = [nxt() for _ in range(k_bands)]
    pb = [[nxt() for _ in range(n_bands)] for _ in range(k_bands)]
    pc = [nxt() for _ in range(n_bands)]
    lc = [nxt() for _ in range(n_bands)]
    pd = [nxt() for _ in range(n_bands)]
    off_a = [nxt() for _ in range(k_bands)]
    off_b = [[nxt() for _ in range(n_bands)] for _ in range(k_bands)]
    off_d = [nxt() for _ in range(n_bands)]

    words = []
    for cap in ("Shader", "CooperativeMatrixKHR", "VulkanMemoryModel"):
        words += inst(OpCapability, CAPABILITY[cap])
    words += inst(OpExtension, *enc_str("SPV_KHR_cooperative_matrix"))
    words += inst(OpMemoryModel, 0, 3)  # Logical, Vulkan
    words += inst(OpEntryPoint, 5, main, *enc_str("main"), va, vb, vd)
    words += inst(OpExecutionMode, main, 17, 32, 1, 1)  # LocalSize
    words += inst(OpDecorate, buf, 2)                    # Block
    words += inst(OpDecorate, arr, 6, 4)                 # ArrayStride
    words += inst(OpMemberDecorate, buf, 0, 35, 0)       # Offset 0
    for i, v in enumerate((va, vb, vd)):
        words += inst(OpDecorate, v, 34, 0)
        words += inst(OpDecorate, v, 33, i)
    words += inst(OpTypeVoid, void)
    words += inst(OpTypeFunction, fnty, void)
    words += inst(OpTypeFloat, f32, 32)
    words += inst(OpTypeInt, u32, 32, 0)
    words += inst(OpTypeRuntimeArray, arr, f32)
    words += inst(OpTypeStruct, buf, arr)
    words += inst(OpTypePointer, pbuf, 12, buf)
    words += inst(OpTypePointer, pf, 12, f32)
    for v in (va, vb, vd):
        words += inst(OpVariable, pbuf, v, 12)
    words += inst(OpConstant, u32, u0, 0)
    words += inst(OpConstant, u32, u3, 3)
    words += inst(OpConstant, u32, u16, 16)
    words += inst(OpConstant, u32, lay_rm, ROW_MAJOR)
    for i, u in enumerate(use):
        words += inst(OpConstant, u32, u, i)
    words += inst(OpConstant, u32, s_a, cin)
    words += inst(OpConstant, u32, s_b, cout)
    words += inst(OpConstant, u32, s_d, cout)
    for i, u in enumerate(use):
        words += inst(OpTypeCooperativeMatrixKHR, cm[i], f32, u3, u16, u16, u)
    words += inst(OpConstantNull, cm[USE_C], cnull)
    for k in range(k_bands):
        words += inst(OpConstant, u32, off_a[k], k * 16)
        for n in range(n_bands):
            # B is Cin x Cout, row-major: K-band k starts at row k*16, N-band n at column n*16.
            words += inst(OpConstant, u32, off_b[k][n], k * 16 * cout + n * 16)
    for n in range(n_bands):
        words += inst(OpConstant, u32, off_d[n], n * 16)
    words += inst(OpFunction, void, main, 0, fnty)
    words += inst(OpLabel, lbl)
    for k in range(k_bands):
        words += inst(OpAccessChain, pf, pa[k], va, u0, off_a[k])
        words += inst(OpCooperativeMatrixLoadKHR, cm[USE_A], la[k], pa[k], lay_rm, s_a)
        for n in range(n_bands):
            words += inst(OpAccessChain, pf, pb[k][n], vb, u0, off_b[k][n])
            words += inst(OpCooperativeMatrixLoadKHR, cm[USE_B], lb[k][n], pb[k][n], lay_rm, s_b)
            if k == 0 and accumulate:
                words += inst(OpAccessChain, pf, pc[n], vd, u0, off_d[n])
                words += inst(OpCooperativeMatrixLoadKHR, cm[USE_C], lc[n], pc[n], lay_rm, s_d)
                csrc = lc[n]
            elif k == 0:
                csrc = cnull
            else:
                csrc = tile[k - 1][n]
            words += inst(OpCooperativeMatrixMulAddKHR, cm[USE_C], tile[k][n], la[k], lb[k][n], csrc)
    for n in range(n_bands):
        words += inst(OpAccessChain, pf, pd[n], vd, u0, off_d[n])
        words += inst(OpCooperativeMatrixStoreKHR, pd[n], tile[k_bands - 1][n], lay_rm, s_d)
    words += [1 << 16 | OpReturn, 1 << 16 | OpFunctionEnd]

    bound = next(ids)
    header = [0x07230203, 0x00010600, 0, bound, 0]
    return struct.pack(f"<{len(header) + len(words)}I", *header, *words)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cin", type=int, default=16, choices=(16, 32))
    ap.add_argument("--cout", type=int, default=16, choices=(16, 32))
    ap.add_argument("--multiply", action="store_true", help="D = conv(A, W) (no accumulate load)")
    a = ap.parse_args()
    blob = emit(cin=a.cin, cout=a.cout, accumulate=not a.multiply)
    with open(a.out, "wb") as f:
        f.write(blob)
    print(a.out, len(blob), "bytes")


if __name__ == "__main__":
    main()
