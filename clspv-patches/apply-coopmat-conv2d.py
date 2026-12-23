"""Add m2v_conv2d_f32 on top of apply-coopmat-matmul2d.py: one 16x16x16 f32 1x1 convolution tile.

Signature: m2v_conv2d_f32(const float *act, uint act_stride, const float *w, uint w_stride,
                          float *dst, uint dst_stride, uint flags)
flags bit0 = multiply_accumulate (load C from dst) instead of OpConstantNull. Layout is always
RowMajor: NHWC activations and HWIO 1x1 weights are already the GEMM orientation. The layout
operand must be a constant instruction, so it is a constant 0, not a flag bit. A Cin or Cout of
32 is two calls, the shim advancing the pointers by the band offset. Kh or Kw other than 1 is
not this builtin: SPV_KHR_cooperative_matrix cannot gather an im2col tile. Run after
apply-coopmat-matmul2d.py.
Usage: python3 apply-coopmat-conv2d.py /path/to/clspv   (idempotent)"""
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
prod = root / "lib/SPIRVProducerPass.cpp"
s = prod.read_text()
assert "M2vFloatPtr" in s, "run apply-coopmat-matmul2d.py first"
if "m2v_conv2d_f32" in s:
    print("conv2d already patched")
    sys.exit(0)

a = "  bool M2vMm2dReady = false;\n"
assert a in s
s = s.replace(a, a + """  // metal2vk: m2v_conv2d_f32 -> one 16x16x16 f32 1x1 conv as OpCooperativeMatrixMulAddKHR
  void M2vEmitConv2dCaps(Function &F);
  SPIRVID M2vGenerateConv2d(CallInst *Call);
""", 1)

b = "SPIRVID SPIRVProducerPassImpl::M2vGenerateMatmul2d(CallInst *Call) {\n"
assert b in s
# The conv2d generator is inserted before matmul2d's generator so the call hook below can name it.
s = s.replace(b, """static bool M2vIsConv2d(const Function *Callee) {
  return Callee && (Callee->getName() == "m2v_conv2d_f32" ||
                    Callee->getName() == "m2v_conv2d_f32_tg");
}

void SPIRVProducerPassImpl::M2vEmitConv2dCaps(Function &F) {
  if (M2vMm2dReady)
    return;
  bool found = false;
  for (BasicBlock &BB : F)
    for (Instruction &I : BB)
      if (auto *C = dyn_cast<CallInst>(&I))
        if (M2vIsConv2d(C->getCalledFunction()))
          found = true;
  if (!found)
    return;
  // Reuse the matmul2d 16x16x16 f32 types when that path already emitted them; otherwise emit
  // the same three uses. M2vEmitMm2dCaps runs first and sets M2vMm2dReady when matmul2d is also
  // in the function. A conv-only function still needs the types.
  M2vEmitMm2dCaps(F);
  if (M2vMm2dReady)
    return;
  M2vMm2dReady = true;
  addCapability(spv::CapabilityCooperativeMatrixKHR);
  addCapability(spv::CapabilityVulkanMemoryModel);
  Type *FloatTy = Type::getFloatTy(module->getContext());
  SPIRVID fty = getSPIRVType(FloatTy);
  SPIRVID scope = getSPIRVInt32Constant(3);
  SPIRVID n16 = getSPIRVInt32Constant(16);
  for (uint32_t use = 0; use < 3; use++) {
    SPIRVOperandVec Ops;
    Ops << fty << scope << n16 << n16 << getSPIRVInt32Constant(use);
    M2vMm2dCm[use] = addSPIRVInst<kTypes>(spv::OpTypeCooperativeMatrixKHR, Ops);
  }
  SPIRVOperandVec N;
  N << M2vMm2dCm[2];
  M2vMm2dNull = addSPIRVInst<kConstants>(spv::OpConstantNull, N);
}

SPIRVID SPIRVProducerPassImpl::M2vGenerateConv2d(CallInst *Call) {
  // m2v_conv2d_f32(act, act_stride, w, w_stride, dst, dst_stride, flags). flags bit0 = accumulate.
  // Layout is RowMajor on every operand: a dynamic layout id fails spirv-val, and 1x1 NHWC/HWIO
  // is already row-major GEMM.
  auto *FC = dyn_cast<ConstantInt>(Call->getArgOperand(6));
  if (!FC) {
    errs() << "m2v_conv2d_f32: flags must be a compile-time constant\\n";
    exit(3);
  }
  const uint64_t fl = FC->getZExtValue();
  SPIRVID lay = getSPIRVInt32Constant(0);
  SPIRVID pa = M2vFloatPtr(Call->getArgOperand(0));
  SPIRVID pw = M2vFloatPtr(Call->getArgOperand(2));
  SPIRVID pd = M2vFloatPtr(Call->getArgOperand(4));
  SPIRVOperandVec LA;
  LA << M2vMm2dCm[0] << pa << lay << Call->getArgOperand(1);
  SPIRVID ma = addSPIRVInst(spv::OpCooperativeMatrixLoadKHR, LA);
  SPIRVOperandVec LB;
  LB << M2vMm2dCm[1] << pw << lay << Call->getArgOperand(3);
  SPIRVID mb = addSPIRVInst(spv::OpCooperativeMatrixLoadKHR, LB);
  SPIRVID c = M2vMm2dNull;
  if (fl & 1) {
    SPIRVOperandVec LC;
    LC << M2vMm2dCm[2] << pd << lay << Call->getArgOperand(5);
    c = addSPIRVInst(spv::OpCooperativeMatrixLoadKHR, LC);
  }
  SPIRVOperandVec MA;
  MA << M2vMm2dCm[2] << ma << mb << c;
  SPIRVID r = addSPIRVInst(spv::OpCooperativeMatrixMulAddKHR, MA);
  SPIRVOperandVec ST;
  ST << pd << r << lay << Call->getArgOperand(5);
  addSPIRVInst(spv::OpCooperativeMatrixStoreKHR, ST);
  return SPIRVID();
}

""" + b, 1)

c = "    return M2vGenerateMatmul2d(Call);\n"
assert c in s
s = s.replace(c, c + "  if (M2vIsConv2d(Call->getCalledFunction()))\n    return M2vGenerateConv2d(Call);\n", 1)

d = "      M2vEmitMm2dCaps(F);\n"
assert d in s
s = s.replace(d, d + "      M2vEmitConv2dCaps(F);\n", 1)

prod.write_text(s)
print("patched", prod)
