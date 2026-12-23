"""Add m2v_matmul2d_f32 on top of apply-coopmat-lowering.py: one 16x16x16 f32 cooperative-matrix tile.

Signature: m2v_matmul2d_f32(const float *a, uint lda, const float *b, uint ldb, float *d, uint ldd, uint flags)
-- the pointers are the matmul2d tensors' bases (any valid coopmat storage class), the strides are element
pitches (any id: the validator accepts a dynamic stride), and flags must be a ConstantInt: bit0 = A stored
column-major, bit1 = B stored column-major, bit2 = multiply_accumulate (load C from D) instead of
OpConstantNull. The layout operand of OpCooperativeMatrixLoad/StoreKHR must be a 32-bit constant
instruction, which is why the transpose bits ride in a constant flag word instead of the signature.

Lowering per call: Load A, load B, C = load D or ConstantNull, OpCooperativeMatrixMulAddKHR,
OpCooperativeMatrixStoreKHR to D (always RowMajor). An N=32 matmul2d is two calls, the shim advancing the
B and D pointers by the band offset; the tile is the 16x16x16 f32 shape docs/coopmat-shapes.md lists on
every measured chip. Run after apply-coopmat-lowering.py.
Usage: python3 apply-coopmat-matmul2d.py /path/to/clspv   (idempotent)"""
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
prod = root / "lib/SPIRVProducerPass.cpp"
s = prod.read_text()
assert "M2vGenerateMma" in s, "run apply-coopmat-lowering.py first"
if "m2v_matmul2d_f32" in s:
    print("matmul2d already patched")
    sys.exit(0)

# 1. declarations next to the coopmat members
a = "  SPIRVID M2vVar[4];\n"
assert a in s
s = s.replace(a, a + """  // metal2vk: m2v_matmul2d_f32 -> one 16x16x16 f32 OpCooperativeMatrixMulAddKHR, memory-backed
  void M2vEmitMm2dCaps(Function &F);
  SPIRVID M2vGenerateMatmul2d(CallInst *Call);
  SPIRVID M2vFloatPtr(Value *P);
  bool M2vMm2dReady = false;
  SPIRVID M2vMm2dCm[3], M2vMm2dNull;
""", 1)

# 2. definitions before M2vGenerateMma
b = "SPIRVID SPIRVProducerPassImpl::M2vGenerateMma(CallInst *Call) {\n"
assert b in s
s = s.replace(b, """static bool M2vIsMm2d(const Function *Callee) {
  // the header splits the entry point by storage class (extern "C" cannot overload on address
  // space): m2v_matmul2d_f32 for device tensors, m2v_matmul2d_f32_tg for threadgroup ones
  return Callee && (Callee->getName() == "m2v_matmul2d_f32" ||
                    Callee->getName() == "m2v_matmul2d_f32_tg");
}

void SPIRVProducerPassImpl::M2vEmitMm2dCaps(Function &F) {
  if (M2vMm2dReady)
    return;
  bool found = false;
  for (BasicBlock &BB : F)
    for (Instruction &I : BB)
      if (auto *C = dyn_cast<CallInst>(&I))
        if (M2vIsMm2d(C->getCalledFunction()))
          found = true;
  if (!found)
    return;
  M2vMm2dReady = true;
  addCapability(spv::CapabilityCooperativeMatrixKHR);
  addCapability(spv::CapabilityVulkanMemoryModel);
  Type *FloatTy = Type::getFloatTy(module->getContext());
  SPIRVID fty = getSPIRVType(FloatTy);
  SPIRVID scope = getSPIRVInt32Constant(3); // Subgroup
  SPIRVID n16 = getSPIRVInt32Constant(16);
  for (uint32_t use = 0; use < 3; use++) { // 0 = A, 1 = B, 2 = Accumulator
    SPIRVOperandVec Ops;
    Ops << fty << scope << n16 << n16 << getSPIRVInt32Constant(use);
    M2vMm2dCm[use] = addSPIRVInst<kTypes>(spv::OpTypeCooperativeMatrixKHR, Ops);
  }
  SPIRVOperandVec N;
  N << M2vMm2dCm[2];
  M2vMm2dNull = addSPIRVInst<kConstants>(spv::OpConstantNull, N);
}

// Coopmat loads and stores need a pointer to a scalar. A threadgroup array used at offset 0 has no GEP left, so its
// value is the variable itself, a pointer to the array: step down to the first float.
SPIRVID SPIRVProducerPassImpl::M2vFloatPtr(Value *P) {
  auto *GV = dyn_cast<GlobalVariable>(P);
  if (!GV || GV->getValueType()->isFloatTy())
    return getSPIRVValue(P);
  SPIRVOperandVec A;
  A << getSPIRVPointerType(P->getType(), Type::getFloatTy(module->getContext())) << P;
  for (Type *T = GV->getValueType(); !T->isFloatTy();) {
    if (auto *Arr = dyn_cast<ArrayType>(T)) {
      T = Arr->getElementType();
    } else if (isa<StructType>(T) && T->getStructNumElements()) {
      T = T->getStructElementType(0);
    } else {
      errs() << "m2v cooperative-matrix builtin: " << GV->getName() << " does not start with a float\\n";
      exit(3);
    }
    A << getSPIRVInt32Constant(0);
  }
  return addSPIRVInst(spv::OpAccessChain, A);
}

SPIRVID SPIRVProducerPassImpl::M2vGenerateMatmul2d(CallInst *Call) {
  // m2v_matmul2d_f32(a, lda, b, ldb, d, ldd, flags): bit0/bit1 pick the ColumnMajor load layout, bit2 the
  // accumulating C operand. Layout must be a constant instruction, so flags must be constant; refuse
  // loudly otherwise (a guessed layout would silently compute the wrong matrix).
  auto *FC = dyn_cast<ConstantInt>(Call->getArgOperand(6));
  if (!FC) {
    errs() << "m2v_matmul2d_f32: flags must be a compile-time constant\\n";
    exit(3);
  }
  const uint64_t fl = FC->getZExtValue();
  SPIRVID lay_a = getSPIRVInt32Constant((int)(fl & 1));
  SPIRVID lay_b = getSPIRVInt32Constant((int)((fl >> 1) & 1));
  SPIRVID lay_rm = getSPIRVInt32Constant(0);
  SPIRVID pa = M2vFloatPtr(Call->getArgOperand(0));
  SPIRVID pb = M2vFloatPtr(Call->getArgOperand(2));
  SPIRVID pd = M2vFloatPtr(Call->getArgOperand(4));
  SPIRVOperandVec LA;
  LA << M2vMm2dCm[0] << pa << lay_a << Call->getArgOperand(1);
  SPIRVID ma = addSPIRVInst(spv::OpCooperativeMatrixLoadKHR, LA);
  SPIRVOperandVec LB;
  LB << M2vMm2dCm[1] << pb << lay_b << Call->getArgOperand(3);
  SPIRVID mb = addSPIRVInst(spv::OpCooperativeMatrixLoadKHR, LB);
  SPIRVID c = M2vMm2dNull;
  if (fl & 4) {
    SPIRVOperandVec LC;
    LC << M2vMm2dCm[2] << pd << lay_rm << Call->getArgOperand(5);
    c = addSPIRVInst(spv::OpCooperativeMatrixLoadKHR, LC);
  }
  SPIRVOperandVec MA;
  MA << M2vMm2dCm[2] << ma << mb << c;
  SPIRVID r = addSPIRVInst(spv::OpCooperativeMatrixMulAddKHR, MA);
  SPIRVOperandVec ST;
  ST << pd << r << lay_rm << Call->getArgOperand(5);
  addSPIRVInst(spv::OpCooperativeMatrixStoreKHR, ST);
  return SPIRVID(); // void builtin: the call produces no value
}

""" + b, 1)

# 3. call hook after the mma one
c = "    return M2vGenerateMma(Call);\n"
assert c in s
s = s.replace(c, c + "  if (M2vIsMm2d(Call->getCalledFunction()))\n    return M2vGenerateMatmul2d(Call);\n", 1)

# 4. per-function scan next to the coopvar emission
d = "      M2vEmitCoopVars(F);\n"
assert d in s
s = s.replace(d, d + "      M2vEmitMm2dCaps(F);\n", 1)

# 5. the binary writer aborts on an opcode it does not list. Load has a result type and a result id (the OpFmaKHR group),
# Store has neither (the OpStore group).
e = "    case spv::OpCooperativeMatrixMulAddKHR:\n"
assert s.count(e) == 1
s = s.replace(e, e + "    case spv::OpCooperativeMatrixLoadKHR:\n", 1)
f = "    case spv::OpStore:\n    case spv::OpImageWrite:\n"
assert s.count(f) == 1
s = s.replace(f, "    case spv::OpStore:\n    case spv::OpCooperativeMatrixStoreKHR:\n    case spv::OpImageWrite:\n", 1)

# 6. these modules use the Vulkan memory model too, which bans the Coherent decoration. The builtins that take float
# pointers are named m2v_*_f32 (or _f32_tg) or m2v_cm16_*; m2v_mma_f32 takes vectors and is already covered.
g = "static bool M2vModuleUsesMma(const Module *M) {"
assert s.count(g) == 1
s = s.replace(g, g + """
  if (M)
    for (const Function &F : *M)
      if (F.getName().starts_with("m2v_cm16_") ||
          (F.getName().starts_with("m2v_") && F.getName().contains("_f32")))
        return true;
 """, 1)

# 7. clspv infers what a pointer points to from its users, and knows nothing about a declared-only function. Every pointer
# an m2v_*_f32 or m2v_cm16_* builtin takes is to float.
types = root / "lib/Types.cpp"
t = types.read_text()
h = "    case clspv::Builtins::kBuiltinNone:\n      if (!call->getCalledFunction()->isDeclaration()) {\n"
assert t.count(h) == 1
t = t.replace(h, """    case clspv::Builtins::kBuiltinNone:
      if (call->getCalledFunction()->isDeclaration()) {
        const StringRef m2v = call->getCalledFunction()->getName();
        if (m2v.starts_with("m2v_cm16_") || (m2v.starts_with("m2v_") && m2v.contains("_f32")))
          return Type::getFloatTy(context);
      }
      if (!call->getCalledFunction()->isDeclaration()) {
""", 1)

types.write_text(t)
prod.write_text(s)
print("patched", prod)
