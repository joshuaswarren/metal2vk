#!/usr/bin/env python3
"""Emit native relative subgroup shuffles for the opt-in Metal FP32 overloads.

The scalar and short-vector overloads carry the value and the unsigned lane
*delta*, not an absolute lane index. Emit them directly rather than computing
SubgroupLocalInvocationId +/- delta and clamping to the calling lane.

Usage: python3 apply-relative-shuffle.py /path/to/clspv
"""
import pathlib
import sys

CALL = "  auto &func_info = Builtins::Lookup(Call->getCalledFunction());\n"
LOWERING = '''  // metal2vk: native relative subgroup shuffles (scalar or vector FP32).
  StringRef M2vCallee = Call->getCalledFunction()->getName();
  const bool M2vShuffleUp = M2vCallee.starts_with("m2v_relative_shuffle_up_f32");
  if (M2vShuffleUp || M2vCallee.starts_with("m2v_relative_shuffle_down_f32")) {
    addCapability(spv::CapabilityGroupNonUniform);
    addCapability(spv::CapabilityGroupNonUniformShuffleRelative);
    SPIRVOperandVec Ops;
    Ops << Call->getType() << getSPIRVInt32Constant(spv::ScopeSubgroup)
        << Call->getArgOperand(0) << Call->getArgOperand(1);
    return addSPIRVInst(M2vShuffleUp ? spv::OpGroupNonUniformShuffleUp
                                   : spv::OpGroupNonUniformShuffleDown, Ops);
  }

'''
WRITER = "    case spv::OpGroupNonUniformShuffleXor:\n"
RELATIVE_CASES = "    case spv::OpGroupNonUniformShuffleUp:\n    case spv::OpGroupNonUniformShuffleDown:\n"


def main():
    path = pathlib.Path(sys.argv[1]) / "lib/SPIRVProducerPass.cpp"
    text = path.read_text()
    if LOWERING in text and RELATIVE_CASES in text:
        print("relative shuffle lowering already present")
        return
    if text.count(CALL) != 1 or text.count(WRITER) != 1 or LOWERING in text or RELATIVE_CASES in text:
        sys.exit("relative shuffle: expected unpatched producer call and writer anchors")
    path.write_text(text.replace(CALL, LOWERING + CALL, 1).replace(WRITER, WRITER + RELATIVE_CASES, 1))
    print("patched", path)


if __name__ == "__main__":
    main()
