// SPDX-License-Identifier: MIT
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#if __has_include("llvm/Plugins/PassPlugin.h")
#include "llvm/Plugins/PassPlugin.h"
#else
#include "llvm/Passes/PassPlugin.h"
#endif
#include <algorithm>

using namespace llvm;

namespace {

// Hoist address calculation only. In particular, never move a constant-buffer
// load: later Vulkan descriptor lowering and coherent access handling must see
// the original loads at their original control-flow positions.
class HoistConstantGEP : public PassInfoMixin<HoistConstantGEP> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    if (F.getCallingConv() != CallingConv::SPIR_KERNEL &&
        F.getCallingConv() != CallingConv::SPIR_FUNC)
      return PreservedAnalyses::all();

    auto &LI = AM.getResult<LoopAnalysis>(F);
    auto &DT = AM.getResult<DominatorTreeAnalysis>(F);
    auto Loops = LI.getLoopsInPreorder();
    bool Changed = false;
    // Inner first: an address promoted into an inner preheader can then be
    // promoted once more if all its operands also dominate the outer one.
    for (auto I = Loops.rbegin(), E = Loops.rend(); I != E; ++I) {
      Loop *L = *I;
      auto *Preheader = L->getLoopPreheader();
      if (!Preheader)
        continue;
      auto *Insert = Preheader->getTerminator();
      SmallVector<GetElementPtrInst *, 8> Existing;
      SmallVector<GetElementPtrInst *, 16> Candidates;
      for (Instruction &Inst : *Preheader)
        if (auto *G = dyn_cast<GetElementPtrInst>(&Inst))
          if (G->getPointerAddressSpace() == 2)
            Existing.push_back(G);
      SmallVector<BasicBlock *, 16> Blocks;
      for (BasicBlock *BB : L->blocks())
        if (LI.getLoopFor(BB) == L)
          Blocks.push_back(BB);
      // A defining instruction dominates its users. Visit shallower
      // dominator nodes first and respect instruction order inside a block
      // so a chain of eligible GEPs can move in one scan.
      std::stable_sort(Blocks.begin(), Blocks.end(), [&](BasicBlock *A, BasicBlock *B) {
        return DT.getNode(A)->getLevel() < DT.getNode(B)->getLevel();
      });
      for (BasicBlock *BB : Blocks) {
        for (Instruction &Inst : *BB) {
          auto *G = dyn_cast<GetElementPtrInst>(&Inst);
          if (!G || G->getPointerAddressSpace() != 2 ||
              !G->getType()->isPointerTy() || G->hasAllZeroIndices())
            continue;
          Candidates.push_back(G);
        }
      }

      for (auto *G : Candidates) {
        bool Available = true;
        for (Value *Op : G->operands()) {
          if (!L->isLoopInvariant(Op)) {
            Available = false;
            break;
          }
          auto *Def = dyn_cast<Instruction>(Op);
          if (Def && !DT.dominates(Def, Insert)) {
            Available = false;
            break;
          }
        }
        if (!Available)
          continue;

        // GEP is a pure address calculation, including when `inbounds`
        // would produce poison. Hoisting adds no uses on untaken paths.
        // Match the source element type explicitly: opaque pointers alone
        // cannot distinguish different element strides. Keep flags/indices.
        GetElementPtrInst *Duplicate = nullptr;
        for (auto *Prior : Existing)
          if (Prior->getSourceElementType() == G->getSourceElementType() &&
              Prior->isIdenticalTo(G)) {
            Duplicate = Prior;
            break;
          }
        if (Duplicate) {
          G->replaceAllUsesWith(Duplicate);
          G->eraseFromParent();
        } else {
          G->moveBefore(*Preheader, Insert->getIterator());
          Existing.push_back(G);
        }
        Changed = true;
      }
    }

    if (!Changed)
      return PreservedAnalyses::all();
    PreservedAnalyses PA;
    PA.preserveSet<CFGAnalyses>();
    return PA;
  }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "m2v-constant-gep", LLVM_VERSION_STRING,
          [](PassBuilder &PB) {
            PB.registerPipelineParsingCallback(
                [](StringRef Name, FunctionPassManager &FPM,
                   ArrayRef<PassBuilder::PipelineElement>) {
                  if (Name != "m2v-hoist-constant-gep")
                    return false;
                  FPM.addPass(HoistConstantGEP());
                  return true;
                });
          }};
}
