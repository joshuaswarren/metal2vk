"""bfloat operands and lane-readable results for the m2v_cm16_* tile, on top of apply-coopmat-epilogue.py.

  void  m2v_cm16_mma_bf16(const ushort *a, uint lda, const ushort *b, uint ldb, uint flags)   (and _tg)
                                            tile += A*B with A and B bfloat; flags as for m2v_cm16_mma
  void  m2v_cm16_share(uint at, uint size)  store the tile row-major at `at` in a Workgroup array of `size` floats
                                            (constant), and synchronize the subgroup
  float m2v_cm16_shared(uint i)             element i of that array, for a lane of the subgroup that stored it

mma_bf16 loads 16x16 BFloat16KHR matrices and multiplies them into the f32 tile (the 16x16x16 bf16/bf16/f32 shape of
docs/coopmat-shapes.md). The buffers stay arrays of 16-bit integers: sweep/bfloat_to_i16.py retypes bfloat before clspv,
and SPV_KHR_cooperative_matrix only asks for a pointer to a scalar.

share/shared exist because an mpp cooperative tensor lets each lane ask for its elements' rows and columns, while the
mapping of a cooperative matrix's components to invocations is implementation-dependent. Memory is the way between the
two. The module uses the Vulkan memory model, where another invocation sees a store only if it is made available and
then visible: the store carries MakePointerAvailable, the reads MakePointerVisible, both at Subgroup scope, with a
subgroup barrier between them. A second barrier, before the store, keeps it behind the reads of the previous tile.
Run after apply-coopmat-epilogue.py. Usage: python3 apply-coopmat-bf16-tile.py /path/to/clspv   (idempotent)"""
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
prod = root / "lib/SPIRVProducerPass.cpp"
s = prod.read_text()
assert "M2vGenerateCm16" in s, "run apply-coopmat-epilogue.py first"
if "M2vEmitCm16Bf16" in s:
    print("coopmat bf16 tile already patched")
    sys.exit(0)


def sub(old, new):
    global s
    assert s.count(old) == 1, f"anchor must match once, found {s.count(old)}: {old!r}"
    s = s.replace(old, new)


# 1. declarations
sub("  SPIRVID M2vCm16PtrTy, M2vCm16PtrFloat, M2vCm16Var;\n", """  SPIRVID M2vCm16PtrTy, M2vCm16PtrFloat, M2vCm16Var;
  // metal2vk: bfloat operands of the tile, and the Workgroup array that hands it to the lanes
  void M2vEmitCm16Bf16();
  void M2vEmitCm16Share();
  SPIRVID M2vBf16Cm[2], M2vShareVar, M2vSharePtrFloat;
""")
sub("  SPIRVID M2vFloatPtr(Value *P);\n", "  SPIRVID M2vFloatPtr(Value *P, Type *Elem = nullptr);\n")

# 2. the step down from a threadgroup array to its first element works for the 16-bit words too
sub("SPIRVID SPIRVProducerPassImpl::M2vFloatPtr(Value *P) {\n",
    "SPIRVID SPIRVProducerPassImpl::M2vFloatPtr(Value *P, Type *Elem) {\n"
    "  if (!Elem)\n    Elem = Type::getFloatTy(module->getContext());\n")
sub("  if (!GV || GV->getValueType()->isFloatTy())\n", "  if (!GV || GV->getValueType() == Elem)\n")
sub("  A << getSPIRVPointerType(P->getType(), Type::getFloatTy(module->getContext())) << P;\n"
    "  for (Type *T = GV->getValueType(); !T->isFloatTy();) {\n",
    "  A << getSPIRVPointerType(P->getType(), Elem) << P;\n  for (Type *T = GV->getValueType(); T != Elem;) {\n")
sub('" does not start with a float\\n"', '" does not start with the element type the builtin takes\\n"')

# 3. types, capabilities and the array, the first time a module needs them
sub("""  SPIRVOperandVec V;
  V << M2vCm16PtrTy << (uint32_t)spv::StorageClassFunction;
""", """  for (BasicBlock &BB : F)
    for (Instruction &I : BB)
      if (auto *C = dyn_cast<CallInst>(&I))
        if (Function *Callee = C->getCalledFunction()) {
          if (Callee->getName().starts_with("m2v_cm16_mma_bf16"))
            M2vEmitCm16Bf16();
          else if (Callee->getName() == "m2v_cm16_share")
            M2vEmitCm16Share();
        }
  SPIRVOperandVec V;
  V << M2vCm16PtrTy << (uint32_t)spv::StorageClassFunction;
""")
sub("void SPIRVProducerPassImpl::M2vEmitCm16Var(Function &F) {\n", """void SPIRVProducerPassImpl::M2vEmitCm16Bf16() {
  if (M2vBf16Cm[0].isValid())
    return;
  addCapability(spv::CapabilityBFloat16TypeKHR);
  addCapability(spv::CapabilityBFloat16CooperativeMatrixKHR);
  SPIRVOperandVec B;
  B << (uint32_t)16 << (uint32_t)spv::FPEncodingBFloat16KHR;
  SPIRVID bf16 = addSPIRVInst<kTypes>(spv::OpTypeFloat, B);
  SPIRVID scope = getSPIRVInt32Constant(3); // Subgroup
  SPIRVID n16 = getSPIRVInt32Constant(16);
  for (uint32_t use = 0; use < 2; use++) { // 0 = A, 1 = B
    SPIRVOperandVec M;
    M << bf16 << scope << n16 << n16 << getSPIRVInt32Constant(use);
    M2vBf16Cm[use] = addSPIRVInst<kTypes>(spv::OpTypeCooperativeMatrixKHR, M);
  }
}

void SPIRVProducerPassImpl::M2vEmitCm16Share() {
  if (M2vShareVar.isValid())
    return;
  // one array for the module, as large as the largest request
  uint64_t size = 0;
  for (Function &Any : *module)
    for (BasicBlock &BB : Any)
      for (Instruction &I : BB)
        if (auto *C = dyn_cast<CallInst>(&I))
          if (C->getCalledFunction() && C->getCalledFunction()->getName() == "m2v_cm16_share") {
            auto *N = dyn_cast<ConstantInt>(C->getArgOperand(1));
            if (!N) {
              errs() << "m2v_cm16_share: size must be a compile-time constant\\n";
              exit(3);
            }
            size = std::max(size, N->getZExtValue());
          }
  LLVMContext &Ctx = module->getContext();
  Type *FloatTy = Type::getFloatTy(Ctx);
  M2vSharePtrFloat = getSPIRVPointerType(PointerType::get(Ctx, clspv::AddressSpace::Local), FloatTy);
  SPIRVOperandVec A, P;
  A << FloatTy << getSPIRVInt32Constant((uint32_t)size);
  SPIRVID array = addSPIRVInst<kTypes>(spv::OpTypeArray, A);
  P << (uint32_t)spv::StorageClassWorkgroup << array;
  SPIRVID ptr = addSPIRVInst<kTypes>(spv::OpTypePointer, P);
  M2vShareVar = addSPIRVGlobalVariable(ptr, spv::StorageClassWorkgroup, SPIRVID(), SPIRVID(), /*add_interface=*/true);
}

void SPIRVProducerPassImpl::M2vEmitCm16Var(Function &F) {
""")

# 4. the calls
sub('  if (Op == "mma") {\n', """  if (Op == "share") {
    auto barrier = [&]() { // Subgroup execution and memory, AcquireRelease | WorkgroupMemory
      SPIRVOperandVec B;
      B << getSPIRVInt32Constant(3) << getSPIRVInt32Constant(3) << getSPIRVInt32Constant(0x108);
      addSPIRVInst(spv::OpControlBarrier, B);
    };
    barrier();
    SPIRVOperandVec A, S;
    A << M2vSharePtrFloat << M2vShareVar << arg(0);
    SPIRVID p = addSPIRVInst(spv::OpAccessChain, A);
    SPIRVID t = read();
    S << p << t << getSPIRVInt32Constant(0) << getSPIRVInt32Constant(16)
      << (uint32_t)(spv::MemoryAccessMakePointerAvailableMask | spv::MemoryAccessNonPrivatePointerMask)
      << getSPIRVInt32Constant(3);
    addSPIRVInst(spv::OpCooperativeMatrixStoreKHR, S);
    barrier();
    return SPIRVID();
  }
  if (Op == "shared") {
    SPIRVOperandVec A, L;
    A << M2vSharePtrFloat << M2vShareVar << arg(0);
    SPIRVID p = addSPIRVInst(spv::OpAccessChain, A);
    L << Call->getType() << p
      << (uint32_t)(spv::MemoryAccessMakePointerVisibleMask | spv::MemoryAccessNonPrivatePointerMask)
      << getSPIRVInt32Constant(3);
    return addSPIRVInst(spv::OpLoad, L);
  }
  if (Op == "mma" || Op == "mma_bf16") {
    const bool bf16 = Op == "mma_bf16";
    Type *Elem = bf16 ? Type::getInt16Ty(module->getContext()) : Type::getFloatTy(module->getContext());
""")
sub("    SPIRVID pa = M2vFloatPtr(arg(0)), pb = M2vFloatPtr(arg(2));\n",
    "    SPIRVID pa = M2vFloatPtr(arg(0), Elem), pb = M2vFloatPtr(arg(2), Elem);\n")
sub("    A << M2vMm2dCm[0] << pa << getSPIRVInt32Constant((uint32_t)(fl & 1)) << arg(1);\n",
    "    A << (bf16 ? M2vBf16Cm[0] : M2vMm2dCm[0]) << pa << getSPIRVInt32Constant((uint32_t)(fl & 1)) << arg(1);\n")
sub("    B << M2vMm2dCm[1] << pb << getSPIRVInt32Constant((uint32_t)((fl >> 1) & 1)) << arg(3);\n",
    "    B << (bf16 ? M2vBf16Cm[1] : M2vMm2dCm[1]) << pb << getSPIRVInt32Constant((uint32_t)((fl >> 1) & 1)) << arg(3);\n")

# 5. the extension string
sub("  if (CapabilitySet.count(spv::CapabilityCooperativeMatrixKHR)) {\n",
    "  if (CapabilitySet.count(spv::CapabilityBFloat16TypeKHR)) {\n"
    '    addSPIRVInst<kExtensions>(spv::OpExtension, "SPV_KHR_bfloat16");\n  }\n'
    "  if (CapabilitySet.count(spv::CapabilityCooperativeMatrixKHR)) {\n")

# 6. what the pointers of the declared-only builtin point to
types = root / "lib/Types.cpp"
t = types.read_text()
h = '        if (m2v.starts_with("m2v_cm16_") || (m2v.starts_with("m2v_") && m2v.contains("_f32")))\n'
assert t.count(h) == 1
t = t.replace(h, '        if (m2v.starts_with("m2v_cm16_mma_bf16"))\n          return Type::getInt16Ty(context);\n' + h)

types.write_text(t)
prod.write_text(s)
print("patched", prod)
