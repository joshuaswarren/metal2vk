"""Lower pointer-typed OpSelect in the producer by distributing loads.

SimplifyCFG if-converts a compare-and-pick diamond on Workgroup pointers
into `select i1 %c, ptr addrspace(3) %a, ptr addrspace(3) %b` feeding a
single load (seen in the nvfp4_argmax / vlmb repro modules: group_indices
and group_values reduction scratch). That IR is legal in LLVM, but Vulkan
has no OpSelect on pointers and VK_KHR_variable_pointers covers only
StorageBuffer, so the emitted module fails spirv-val with "Expected both
objects to be of Result Type: Select".

Fix: before SPIRVProducerPassImpl generates anything, re-expand each
pointer-typed select (outside the Global/StorageBuffer address space)
whose transitive uses are loads through GEP/cast chains back into the
guarded diamond SimplifyCFG folded: split the block at each load, branch
on the select's own condition, and emit one load per arm in its own arm
block joined by a phi. Exactly one load executes per original load — no
speculative dereference of the unselected arm, so guarded/OOB addresses
stay guarded (the Trellis/Weaver partials[lane] class that removed
sweep/guarded_wg_load_select.py) and volatile/atomic load counts are
preserved. A zero-offset chain GEP is re-expressed as a typed zero walk
of the operand element type so the emitted access chain stays typed end
to end. Selects with any other use (stores, calls, pointer arithmetic)
are left alone.

The diamond has two arms, and clspv only structures one-armed branches, so
three things keep it valid. The producer takes a branch's false successor as
its merge block; for a diamond that is an arm, and the other arm then jumps
into the construct from outside. The join is recorded and used instead
(older spirv-val versions, up to 2025.1 at least, do not notice). A load in a
loop header moves to a block of its own first: OpLoopMerge has to be followed
by the loop's own branch. A load in a loop latch leaves the rest of the latch
in a block after the join: a merge block cannot also be a continue target.

Tested against clspv f2b01dd6 plus apply-coopmat-lowering.py,
apply-coopmat-f16.py, apply-undef-pointer-type.py,
apply-simplify-ptr-bitcast-converge.py, apply-untyped-gep-predicate.py,
apply-untyped-capability-gate.py, apply-implicit-casts-converge.py,
apply-implicit-casts-hash-break.py, apply-simplify-iteration-hash-break.py
and apply-simplify-no-exit.py.

Usage: python3 apply-producer-ptr-select.py /path/to/clspv   (idempotent)
"""
import pathlib
import subprocess
import sys

root = pathlib.Path(sys.argv[1])
prod = root / "lib/SPIRVProducerPass.cpp"

sha = subprocess.check_output(
    ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
).strip()
if not sha.startswith("f2b01dd"):
    print(f"NOTE: clspv HEAD is {sha[:8]} (tested f2b01dd6); anchors may need adjustment",
          file=sys.stderr)

s = prod.read_text()

if "LowerPointerSelects(*module);" in s:
    print("already patched")
    sys.exit(0)

ANCHOR_DECL = (
    "  bool runOnModule(Module &module);\n"
    "\n"
    "  // output the SPIR-V header block\n"
)
NEW_DECL = (
    "  bool runOnModule(Module &module);\n"
    "\n"
    "  // m2v: Vulkan has no OpSelect on pointers, and VK_KHR_variable_pointers\n"
    "  // covers only StorageBuffer. CFG folds can produce a select between two\n"
    "  // Workgroup (or other non-storage-buffer) pointers whose uses are loads\n"
    "  // through GEP/cast chains. Lower those selects by re-expanding each load\n"
    "  // into a guarded diamond: one load per arm under the select's condition,\n"
    "  // joined by a phi (the pre-if-conversion semantics).\n"
    "  void LowerPointerSelects(Module &M);\n"
    "  // the merge block of each diamond it adds, by head block\n"
    "  DenseMap<BasicBlock *, BasicBlock *> PtrSelectJoins;\n"
    "\n"
    "  // output the SPIR-V header block\n"
)

ANCHOR_DEF = "bool SPIRVProducerPassImpl::runOnModule(Module &M) {"
NEW_DEF = """// Best-effort element type of an opaque pointer value: the global value
// type, a GEP's walked result type, or an alloca's allocated type.
static Type *PointerElemType(Value *V) {
  if (auto *GV = dyn_cast<GlobalVariable>(V)) {
    return GV->getValueType();
  }
  if (auto *GEP = dyn_cast<GetElementPtrInst>(V)) {
    return GEP->getResultElementType();
  }
  if (auto *GEP = dyn_cast<GEPOperator>(V)) {
    return GEP->getResultElementType();
  }
  if (auto *AI = dyn_cast<AllocaInst>(V)) {
    return AI->getAllocatedType();
  }
  return nullptr;
}

void SPIRVProducerPassImpl::LowerPointerSelects(Module &M) {
  for (Function &F : M) {
    if (F.isDeclaration()) {
      continue;
    }
    SmallVector<SelectInst *, 4> Selects;
    for (BasicBlock &BB : F) {
      for (Instruction &I : BB) {
        if (auto *SI = dyn_cast<SelectInst>(&I)) {
          if (SI->getType()->isPointerTy() &&
              SI->getType()->getPointerAddressSpace() !=
                  clspv::AddressSpace::Global) {
            Selects.push_back(SI);
          }
        }
      }
    }

    for (SelectInst *SI : Selects) {
      // Gather the GEP/cast DAG from the select down to its loads. Any
      // other use (a store, a call, arithmetic on the pointer) cannot be
      // distributed, so leave that select alone.
      SmallPtrSet<Instruction *, 16> Chain;
      SmallVector<Instruction *, 8> Stack{SI};
      SmallVector<LoadInst *, 4> Loads;
      bool Ok = true;
      while (!Stack.empty() && Ok) {
        Instruction *N = Stack.pop_back_val();
        for (User *U : N->users()) {
          auto *UI = cast<Instruction>(U);
          if (auto *LI = dyn_cast<LoadInst>(UI)) {
            Loads.push_back(LI);
          } else if (isa<GetElementPtrInst>(UI) || isa<BitCastInst>(UI) ||
                     isa<AddrSpaceCastInst>(UI)) {
            if (Chain.insert(UI).second) {
              Stack.push_back(UI);
            }
          } else {
            Ok = false;
            break;
          }
        }
      }
      if (!Ok || Loads.empty()) {
        continue;
      }

      for (LoadInst *L : Loads) {
        // Re-form the pre-if-conversion diamond around this load: split
        // its block, branch on the select's condition into two arm
        // blocks, and join with a phi. Each arm's load executes only
        // under its own guard, so no unselected address is dereferenced
        // and each load's dynamic count matches the source program.
        DominatorTree DT(F);
        LoopInfo LI(DT);
        BasicBlock *HeadBB = L->getParent();
        const Loop *InLoop = LI.getLoopFor(HeadBB);
        const bool InLatch = InLoop && InLoop->isLoopLatch(HeadBB);
        if (LI.isLoopHeader(HeadBB)) {
          HeadBB = HeadBB->splitBasicBlock(HeadBB->getFirstNonPHIIt(),
                                           "ptrsel.body");
        }
        BasicBlock *JoinBB =
            HeadBB->splitBasicBlock(L->getIterator(), "ptrsel.join");
        if (InLatch) {
          JoinBB->splitBasicBlock(L->getIterator(), "ptrsel.latch");
        }
        PtrSelectJoins[HeadBB] = JoinBB;
        HeadBB->getTerminator()->eraseFromParent();
        BasicBlock *ArmBB[2] = {
            BasicBlock::Create(F.getContext(), "ptrsel.a", &F, JoinBB),
            BasicBlock::Create(F.getContext(), "ptrsel.b", &F, JoinBB)};
        CondBrInst::Create(SI->getCondition(), ArmBB[0], ArmBB[1], HeadBB);
        UncondBrInst::Create(JoinBB, ArmBB[0]);
        UncondBrInst::Create(JoinBB, ArmBB[1]);
        LoadInst *ArmLoad[2];
        for (unsigned OpIdx = 0; OpIdx < 2; ++OpIdx) {
          Instruction *ArmTerm = ArmBB[OpIdx]->getTerminator();
          Value *Operand = SI->getOperand(OpIdx + 1);
          DenseMap<Instruction *, Value *> Memo;
          SmallVector<Instruction *, 8> PostOrder;
          std::function<Value *(Value *)> Rebuild =
              [&](Value *V) -> Value * {
            if (V == SI) {
              return Operand;
            }
            auto *NI = dyn_cast<Instruction>(V);
            if (!NI || !Chain.count(NI)) {
              return V;
            }
            auto It = Memo.find(NI);
            if (It != Memo.end()) {
              return It->second;
            }
            Instruction *Clone = NI->clone();
            for (Use &Op : Clone->operands()) {
              Op = Rebuild(Op.get());
            }
            if (auto *GEP = dyn_cast<GetElementPtrInst>(Clone)) {
              bool AllZero = true;
              for (Value *Idx : GEP->indices()) {
                auto *CI = dyn_cast<ConstantInt>(Idx);
                if (!CI || !CI->isZero()) {
                  AllZero = false;
                  break;
                }
              }
              if (AllZero) {
                // A zero-offset GEP computes the base address, but SPIR-V
                // needs the access chain to be typed so the load sees its
                // own element type. Re-express it as a zero walk of the
                // operand element type down to the original result type.
                Value *Base = GEP->getPointerOperand();
                Type *Target = GEP->getResultElementType();
                Type *Cur = PointerElemType(Base);
                if (Cur == Target) {
                  Clone->deleteValue();
                  Memo[NI] = Base;
                  return Base;
                }
                if (Cur) {
                  SmallVector<Value *, 8> Zeros;
                  Zeros.push_back(
                      ConstantInt::get(Type::getInt32Ty(F.getContext()), 0));
                  while (Cur != Target) {
                    Type *Next = nullptr;
                    if (auto *AT = dyn_cast<ArrayType>(Cur)) {
                      Next = AT->getElementType();
                    } else if (auto *ST = dyn_cast<StructType>(Cur)) {
                      Next = ST->getElementType(0);
                    } else if (auto *VT = dyn_cast<VectorType>(Cur)) {
                      Next = VT->getElementType();
                    } else {
                      break;
                    }
                    Zeros.push_back(ConstantInt::get(
                        Type::getInt32Ty(F.getContext()), 0));
                    Cur = Next;
                  }
                  if (Cur == Target) {
                    auto *NG = GetElementPtrInst::Create(
                        PointerElemType(Base), Base, Zeros);
                    Clone->deleteValue();
                    PostOrder.push_back(NG);
                    Memo[NI] = NG;
                    return NG;
                  }
                }
              }
            }
            PostOrder.push_back(Clone);
            Memo[NI] = Clone;
            return Clone;
          };
          Value *NewPtr = Rebuild(L->getPointerOperand());
          for (Instruction *C : PostOrder) {
            C->insertBefore(ArmTerm->getIterator());
          }
          LoadInst *LA = cast<LoadInst>(L->clone());
          LA->setOperand(L->getPointerOperandIndex(), NewPtr);
          LA->insertBefore(ArmTerm->getIterator());
          ArmLoad[OpIdx] = LA;
        }
        PHINode *Phi = PHINode::Create(L->getType(), 2, "", JoinBB->begin());
        Phi->addIncoming(ArmLoad[0], ArmBB[0]);
        Phi->addIncoming(ArmLoad[1], ArmBB[1]);
        L->replaceAllUsesWith(Phi);
        L->eraseFromParent();
      }

      // The select and the chain are now dead; erase whichever have no
      // remaining uses, tips first until a fixpoint.
      SmallVector<Instruction *, 16> Remaining(Chain.begin(), Chain.end());
      bool Progress = true;
      while (Progress) {
        Progress = false;
        for (auto It = Remaining.begin(); It != Remaining.end();) {
          if ((*It)->use_empty()) {
            (*It)->eraseFromParent();
            It = Remaining.erase(It);
            Progress = true;
          } else {
            ++It;
          }
        }
      }
      if (SI->use_empty()) {
        SI->eraseFromParent();
      }
    }
  }
}

bool SPIRVProducerPassImpl::runOnModule(Module &M) {"""

ANCHOR_CALL = (
    "  module = CloneModule(M);\n"
    "  if (ShowProducerIR) {\n"
)
NEW_CALL = (
    "  module = CloneModule(M);\n"
    "  LowerPointerSelects(*module);\n"
    "  if (ShowProducerIR) {\n"
)

ANCHOR_MERGE = "            MergeBlocks[BB] = false_bb;\n"
NEW_MERGE = (
    "            // m2v: except for a LowerPointerSelects diamond, whose arms meet at\n"
    "            // the recorded join.\n"
    "            auto Join = PtrSelectJoins.find(BB);\n"
    "            MergeBlocks[BB] =\n"
    "                Join != PtrSelectJoins.end() ? Join->second : false_bb;\n"
)

ANCHOR_INC = '#include "llvm/ADT/StringSwitch.h"'
NEW_INC = ('#include "llvm/ADT/SmallPtrSet.h"\n'
           '#include "llvm/ADT/StringSwitch.h"')

for name, old, new in (("include", ANCHOR_INC, NEW_INC),
                       ("decl", ANCHOR_DECL, NEW_DECL),
                       ("def", ANCHOR_DEF, NEW_DEF),
                       ("merge", ANCHOR_MERGE, NEW_MERGE),
                       ("call", ANCHOR_CALL, NEW_CALL)):
    if s.count(old) != 1:
        raise SystemExit(f"{name} anchor count mismatch: {s.count(old)} (want 1)")
    s = s.replace(old, new, 1)

prod.write_text(s)
print(f"done (clspv HEAD {sha[:8]})")
