"""Add the m2v_cm16i_* tile builtins on top of apply-coopmat-epilogue.py: 8-bit matmul2d with an int32 accumulator.

They work on one 16x16 i32 accumulator tile per function, like the f32 tile of the m2v_cm16_* builtins:

  void m2v_cm16i_zero()                               tile = 0
  void m2v_cm16i_load(const int *p, uint stride)      tile = row-major 16x16 at p
  void m2v_cm16i_mma_s8(const char *a, uint lda, const char *b, uint ldb, uint flags)
  void m2v_cm16i_mma_u8(const uchar *a, uint lda, const uchar *b, uint ldb, uint flags)
                                                      tile += A*B; flags bit0/bit1 = A/B stored column-major (constant)
  void m2v_cm16i_store(int *p, uint stride)           row-major 16x16 at p = tile

The pointer builtins also exist with a _tg suffix for threadgroup memory.

clspv integers have no sign in SPIR-V (OpTypeInt N 0), and a cooperative matrix takes its signedness from the operands of
the multiply, so OpCooperativeMatrixMulAddKHR carries it: _s8 sets all four SignedComponents bits, _u8 only those of C and
the result (the destination is int32_t either way). spirv-val accepts any combination, and a missing bit reads -1 as 255:
tools/tests/test_coopmat_int8.py checks the bits. SaturatingAccumulation is not set, so the sum wraps modulo 2^32.
Run after apply-coopmat-epilogue.py. Usage: python3 apply-coopmat-int8.py /path/to/clspv   (idempotent)"""
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
prod = root / "lib/SPIRVProducerPass.cpp"
types = root / "lib/Types.cpp"
s = prod.read_text()
assert "M2vGenerateCm16" in s, "run apply-coopmat-epilogue.py first"
if "M2vGenerateCm16i" in s:
    print("coopmat int8 already patched")
    sys.exit(0)
t = types.read_text()


def sub(text, old, new):
    assert text.count(old) == 1, f"anchor must match once, found {text.count(old)}: {old!r}"
    return text.replace(old, new)


# 1. declarations
s = sub(s, "  SPIRVID M2vCm16PtrTy, M2vCm16PtrFloat, M2vCm16Var;\n", """  SPIRVID M2vCm16PtrTy, M2vCm16PtrFloat, M2vCm16Var;
  // metal2vk: m2v_cm16i_* tile builtins, 8-bit operands and one Function-storage i32 accumulator tile per function
  void M2vEmitCm16iVar(Function &F);
  SPIRVID M2vGenerateCm16i(CallInst *Call);
  SPIRVID M2vScalarPtr(Value *P, Type *Want);
  SPIRVID M2vCm16iTy[3], M2vCm16iNull, M2vCm16iPtrTy, M2vCm16iVar;
""")

# 2. definitions
s = sub(s, "void SPIRVProducerPassImpl::M2vEmitCm16Var(Function &F) {\n", """static bool M2vIsCm16i(const Function *Callee) {
  return Callee && Callee->getName().starts_with("m2v_cm16i_");
}

void SPIRVProducerPassImpl::M2vEmitCm16iVar(Function &F) {
  bool found = false;
  for (BasicBlock &BB : F)
    for (Instruction &I : BB)
      if (auto *C = dyn_cast<CallInst>(&I))
        if (M2vIsCm16i(C->getCalledFunction()))
          found = true;
  if (!found)
    return;
  if (!M2vCm16iPtrTy.isValid()) {
    if (!clspv::Option::Int8Support()) {
      errs() << "m2v_cm16i builtins need 8-bit integers (clspv --int8)\\n";
      exit(3);
    }
    addCapability(spv::CapabilityCooperativeMatrixKHR);
    addCapability(spv::CapabilityVulkanMemoryModel);
    LLVMContext &Ctx = module->getContext();
    SPIRVID scope = getSPIRVInt32Constant(3); // Subgroup
    SPIRVID n16 = getSPIRVInt32Constant(16);
    for (uint32_t use = 0; use < 3; use++) { // 0 = A, 1 = B, 2 = Accumulator
      SPIRVOperandVec Ops;
      Ops << getSPIRVType(use == 2 ? Type::getInt32Ty(Ctx) : Type::getInt8Ty(Ctx)) << scope << n16 << n16
          << getSPIRVInt32Constant(use);
      M2vCm16iTy[use] = addSPIRVInst<kTypes>(spv::OpTypeCooperativeMatrixKHR, Ops);
    }
    SPIRVOperandVec N;
    N << M2vCm16iTy[2];
    M2vCm16iNull = addSPIRVInst<kConstants>(spv::OpConstantNull, N);
    SPIRVOperandVec P;
    P << (uint32_t)spv::StorageClassFunction << M2vCm16iTy[2];
    M2vCm16iPtrTy = addSPIRVInst<kTypes>(spv::OpTypePointer, P);
  }
  SPIRVOperandVec V;
  V << M2vCm16iPtrTy << (uint32_t)spv::StorageClassFunction;
  M2vCm16iVar = addSPIRVInst(spv::OpVariable, V);
}

// M2vFloatPtr for any scalar: a threadgroup array used at offset 0 is the variable itself, so step down to its first element.
SPIRVID SPIRVProducerPassImpl::M2vScalarPtr(Value *P, Type *Want) {
  auto *GV = dyn_cast<GlobalVariable>(P);
  if (!GV || GV->getValueType() == Want)
    return getSPIRVValue(P);
  SPIRVOperandVec A;
  A << getSPIRVPointerType(P->getType(), Want) << P;
  for (Type *T = GV->getValueType(); T != Want;) {
    if (auto *Arr = dyn_cast<ArrayType>(T)) {
      T = Arr->getElementType();
    } else if (isa<StructType>(T) && T->getStructNumElements()) {
      T = T->getStructElementType(0);
    } else {
      errs() << "m2v cooperative-matrix builtin: " << GV->getName() << " does not start with a " << *Want << "\\n";
      exit(3);
    }
    A << getSPIRVInt32Constant(0);
  }
  return addSPIRVInst(spv::OpAccessChain, A);
}

SPIRVID SPIRVProducerPassImpl::M2vGenerateCm16i(CallInst *Call) {
  StringRef Op = Call->getCalledFunction()->getName();
  Op.consume_front("m2v_cm16i_");
  Op.consume_back("_tg");
  const SPIRVID cm = M2vCm16iTy[2];
  Type *I8 = Type::getInt8Ty(module->getContext());
  Type *I32 = Type::getInt32Ty(module->getContext());
  auto arg = [&](unsigned i) { return Call->getArgOperand(i); };
  auto read = [&]() {
    SPIRVOperandVec L;
    L << cm << M2vCm16iVar;
    return addSPIRVInst(spv::OpLoad, L);
  };
  auto write = [&](SPIRVID v) {
    SPIRVOperandVec S;
    S << M2vCm16iVar << v;
    addSPIRVInst(spv::OpStore, S);
    return SPIRVID();
  };
  if (Op == "zero")
    return write(M2vCm16iNull);
  if (Op == "load") {
    SPIRVID p = M2vScalarPtr(arg(0), I32);
    SPIRVOperandVec L;
    L << cm << p << getSPIRVInt32Constant(0) << arg(1);
    return write(addSPIRVInst(spv::OpCooperativeMatrixLoadKHR, L));
  }
  if (Op == "mma_s8" || Op == "mma_u8") {
    auto *FC = dyn_cast<ConstantInt>(arg(4));
    if (!FC) {
      errs() << "m2v_cm16i_mma: flags must be a compile-time constant\\n";
      exit(3);
    }
    const uint64_t fl = FC->getZExtValue();
    uint32_t sign = spv::CooperativeMatrixOperandsMatrixCSignedComponentsKHRMask |
                    spv::CooperativeMatrixOperandsMatrixResultSignedComponentsKHRMask;
    if (Op == "mma_s8")
      sign |= spv::CooperativeMatrixOperandsMatrixASignedComponentsKHRMask |
              spv::CooperativeMatrixOperandsMatrixBSignedComponentsKHRMask;
    SPIRVID pa = M2vScalarPtr(arg(0), I8), pb = M2vScalarPtr(arg(2), I8);
    SPIRVOperandVec A, B;
    A << M2vCm16iTy[0] << pa << getSPIRVInt32Constant((uint32_t)(fl & 1)) << arg(1);
    SPIRVID a = addSPIRVInst(spv::OpCooperativeMatrixLoadKHR, A);
    B << M2vCm16iTy[1] << pb << getSPIRVInt32Constant((uint32_t)((fl >> 1) & 1)) << arg(3);
    SPIRVID b = addSPIRVInst(spv::OpCooperativeMatrixLoadKHR, B);
    SPIRVID c = read();
    SPIRVOperandVec M;
    M << cm << a << b << c << sign;
    return write(addSPIRVInst(spv::OpCooperativeMatrixMulAddKHR, M));
  }
  if (Op == "store") {
    SPIRVID p = M2vScalarPtr(arg(0), I32);
    SPIRVID v = read();
    SPIRVOperandVec S;
    S << p << v << getSPIRVInt32Constant(0) << arg(1);
    addSPIRVInst(spv::OpCooperativeMatrixStoreKHR, S);
    return SPIRVID();
  }
  errs() << "unknown cooperative-matrix tile builtin " << Call->getCalledFunction()->getName() << "\\n";
  exit(3);
}

void SPIRVProducerPassImpl::M2vEmitCm16Var(Function &F) {
""")

# 3. call hook and the per-function variable
s = sub(s, "  if (M2vIsCm16(Call->getCalledFunction()))\n    return M2vGenerateCm16(Call);\n",
        "  if (M2vIsCm16(Call->getCalledFunction()))\n    return M2vGenerateCm16(Call);\n"
        "  if (M2vIsCm16i(Call->getCalledFunction()))\n    return M2vGenerateCm16i(Call);\n")
s = sub(s, "    if (&BB == &F.getEntryBlock())\n      M2vEmitCm16Var(F);\n",
        "    if (&BB == &F.getEntryBlock())\n      M2vEmitCm16Var(F);\n"
        "    if (&BB == &F.getEntryBlock())\n      M2vEmitCm16iVar(F);\n")

# 4. the Vulkan memory model bans the Coherent decoration in these modules too
s = sub(s, '      if (F.getName().starts_with("m2v_cm16_") ||\n',
        '      if (F.getName().starts_with("m2v_cm16_") || F.getName().starts_with("m2v_cm16i_") ||\n')

# 5. what the pointers point to: 8-bit elements for the multiply, i32 for the accumulator's load and store
t = sub(t, "        const StringRef m2v = call->getCalledFunction()->getName();\n",
        "        const StringRef m2v = call->getCalledFunction()->getName();\n"
        "        if (m2v.starts_with(\"m2v_cm16i_\"))\n"
        "          return Type::getIntNTy(context, m2v.starts_with(\"m2v_cm16i_mma\") ? 8 : 32);\n")

types.write_text(t)
prod.write_text(s)
print("patched", prod)
