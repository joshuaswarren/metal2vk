"""Add the m2v_cm16_* tile builtins on top of apply-coopmat-matmul2d.py: MatMul with a fused bias/activation epilogue.

m2v_matmul2d_f32 is one load/multiply/store. A Linear layer with a bias and an activation needs the product to stay in a
cooperative matrix between the multiply and the store. These builtins work on one 16x16 f32 accumulator tile per function:

  void  m2v_cm16_zero()                                 tile = 0
  void  m2v_cm16_load(const float *p, uint stride)      tile = row-major 16x16 at p
  void  m2v_cm16_mma(const float *a, uint lda, const float *b, uint ldb, uint flags)
                                                        tile += A*B; flags bit0/bit1 = A/B stored column-major (constant)
  void  m2v_cm16_bias(const float *p)                   tile[r][c] += p[c]
  uint  m2v_cm16_length()                               components this invocation holds
  float m2v_cm16_get(uint i) / void m2v_cm16_set(uint i, float v)
  void  m2v_cm16_store(float *p, uint stride)           row-major 16x16 at p = tile

The pointer builtins also exist with a _tg suffix for threadgroup memory. The bias is a RowMajor load with stride 0 (the
extension allows a stride of 0 on loads), so it is added as a matrix. It cannot be added per component: which (row, column)
a component index names is implementation-defined. An activation does not depend on the position, so the shim runs it in a
loop over get/set; SPV_KHR_cooperative_matrix has no comparison, select or ExtInst on whole matrices.
Run after apply-coopmat-matmul2d.py. Usage: python3 apply-coopmat-epilogue.py /path/to/clspv   (idempotent)"""
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
prod = root / "lib/SPIRVProducerPass.cpp"
s = prod.read_text()
assert "M2vGenerateMatmul2d" in s, "run apply-coopmat-matmul2d.py first"
if "M2vGenerateCm16" in s:
    print("coopmat epilogue already patched")
    sys.exit(0)


def sub(old, new):
    global s
    assert s.count(old) == 1, f"anchor must match once, found {s.count(old)}: {old!r}"
    s = s.replace(old, new)


# 1. declarations
sub("  SPIRVID M2vMm2dCm[3], M2vMm2dNull;\n", """  SPIRVID M2vMm2dCm[3], M2vMm2dNull;
  // metal2vk: m2v_cm16_* tile builtins, one Function-storage accumulator tile per function
  void M2vEmitCm16Var(Function &F);
  SPIRVID M2vGenerateCm16(CallInst *Call);
  SPIRVID M2vCm16PtrTy, M2vCm16PtrFloat, M2vCm16Var;
""")

# 2. the tile builtins need the capabilities and matrix types of m2v_matmul2d_f32
sub("        if (M2vIsMm2d(C->getCalledFunction()))\n",
    "        if (M2vIsMm2d(C->getCalledFunction()) || M2vIsCm16(C->getCalledFunction()))\n")
sub("void SPIRVProducerPassImpl::M2vEmitMm2dCaps(Function &F) {\n",
    """static bool M2vIsCm16(const Function *Callee) {
  return Callee && Callee->getName().starts_with("m2v_cm16_");
}

void SPIRVProducerPassImpl::M2vEmitMm2dCaps(Function &F) {
""")

# 3. definitions
sub("SPIRVID SPIRVProducerPassImpl::M2vGenerateMatmul2d(CallInst *Call) {\n",
    """void SPIRVProducerPassImpl::M2vEmitCm16Var(Function &F) {
  bool found = false;
  for (BasicBlock &BB : F)
    for (Instruction &I : BB)
      if (auto *C = dyn_cast<CallInst>(&I))
        if (M2vIsCm16(C->getCalledFunction()))
          found = true;
  if (!found)
    return;
  if (!M2vCm16PtrTy.isValid()) {
    LLVMContext &Ctx = module->getContext();
    M2vCm16PtrFloat = getSPIRVPointerType(PointerType::get(Ctx, 0), Type::getFloatTy(Ctx));
    SPIRVOperandVec P;
    P << (uint32_t)spv::StorageClassFunction << M2vMm2dCm[2];
    M2vCm16PtrTy = addSPIRVInst<kTypes>(spv::OpTypePointer, P);
  }
  SPIRVOperandVec V;
  V << M2vCm16PtrTy << (uint32_t)spv::StorageClassFunction;
  M2vCm16Var = addSPIRVInst(spv::OpVariable, V);
}

SPIRVID SPIRVProducerPassImpl::M2vGenerateCm16(CallInst *Call) {
  StringRef Op = Call->getCalledFunction()->getName();
  Op.consume_front("m2v_cm16_");
  Op.consume_back("_tg");
  const SPIRVID cm = M2vMm2dCm[2];
  auto arg = [&](unsigned i) { return Call->getArgOperand(i); };
  auto read = [&]() {
    SPIRVOperandVec L;
    L << cm << M2vCm16Var;
    return addSPIRVInst(spv::OpLoad, L);
  };
  auto write = [&](SPIRVID v) {
    SPIRVOperandVec S;
    S << M2vCm16Var << v;
    addSPIRVInst(spv::OpStore, S);
    return SPIRVID();
  };
  auto element = [&]() {
    SPIRVOperandVec A;
    A << M2vCm16PtrFloat << M2vCm16Var << arg(0);
    return addSPIRVInst(spv::OpAccessChain, A);
  };
  if (Op == "zero")
    return write(M2vMm2dNull);
  if (Op == "load") {
    SPIRVID p = M2vFloatPtr(arg(0));
    SPIRVOperandVec L;
    L << cm << p << getSPIRVInt32Constant(0) << arg(1);
    return write(addSPIRVInst(spv::OpCooperativeMatrixLoadKHR, L));
  }
  if (Op == "mma") {
    auto *FC = dyn_cast<ConstantInt>(arg(4));
    if (!FC) {
      errs() << "m2v_cm16_mma: flags must be a compile-time constant\\n";
      exit(3);
    }
    const uint64_t fl = FC->getZExtValue();
    SPIRVID pa = M2vFloatPtr(arg(0)), pb = M2vFloatPtr(arg(2));
    SPIRVOperandVec A, B;
    A << M2vMm2dCm[0] << pa << getSPIRVInt32Constant((uint32_t)(fl & 1)) << arg(1);
    SPIRVID a = addSPIRVInst(spv::OpCooperativeMatrixLoadKHR, A);
    B << M2vMm2dCm[1] << pb << getSPIRVInt32Constant((uint32_t)((fl >> 1) & 1)) << arg(3);
    SPIRVID b = addSPIRVInst(spv::OpCooperativeMatrixLoadKHR, B);
    SPIRVID c = read();
    SPIRVOperandVec M;
    M << cm << a << b << c;
    return write(addSPIRVInst(spv::OpCooperativeMatrixMulAddKHR, M));
  }
  if (Op == "bias") {
    // RowMajor with stride 0: every row reads p[0..15], so the vector is broadcast down the columns
    SPIRVID p = M2vFloatPtr(arg(0));
    SPIRVOperandVec L;
    L << cm << p << getSPIRVInt32Constant(0) << getSPIRVInt32Constant(0);
    SPIRVID b = addSPIRVInst(spv::OpCooperativeMatrixLoadKHR, L);
    SPIRVID t = read();
    SPIRVOperandVec A;
    A << cm << t << b;
    return write(addSPIRVInst(spv::OpFAdd, A));
  }
  if (Op == "length") {
    SPIRVOperandVec N;
    N << Call->getType() << cm;
    return addSPIRVInst(spv::OpCooperativeMatrixLengthKHR, N);
  }
  if (Op == "get") {
    SPIRVID p = element();
    SPIRVOperandVec L;
    L << Call->getType() << p;
    return addSPIRVInst(spv::OpLoad, L);
  }
  if (Op == "set") {
    SPIRVID p = element();
    SPIRVOperandVec S;
    S << p << arg(1);
    addSPIRVInst(spv::OpStore, S);
    return SPIRVID();
  }
  if (Op == "store") {
    SPIRVID p = M2vFloatPtr(arg(0));
    SPIRVID t = read();
    SPIRVOperandVec S;
    S << p << t << getSPIRVInt32Constant(0) << arg(1);
    addSPIRVInst(spv::OpCooperativeMatrixStoreKHR, S);
    return SPIRVID();
  }
  errs() << "unknown cooperative-matrix tile builtin " << Call->getCalledFunction()->getName() << "\\n";
  exit(3);
}

SPIRVID SPIRVProducerPassImpl::M2vGenerateMatmul2d(CallInst *Call) {
""")

# 4. call hook and the per-function variable (after the capabilities: the variable's type needs the matrix type)
sub("    return M2vGenerateMatmul2d(Call);\n",
    "    return M2vGenerateMatmul2d(Call);\n  if (M2vIsCm16(Call->getCalledFunction()))\n    return M2vGenerateCm16(Call);\n")
# (the hook's `if (entry block)` has no braces, so a line added after it runs for every block: guard the variable itself)
sub("      M2vEmitMm2dCaps(F);\n",
    "      M2vEmitMm2dCaps(F);\n    if (&BB == &F.getEntryBlock())\n      M2vEmitCm16Var(F);\n")

# 5. binary writer: the length query has a result type and a result id
sub("    case spv::OpCooperativeMatrixLoadKHR:\n",
    "    case spv::OpCooperativeMatrixLoadKHR:\n    case spv::OpCooperativeMatrixLengthKHR:\n")

prod.write_text(s)
print("patched", prod)
