#!/usr/bin/env python3
"""Lower opt-in 32-bit Metal group products to OpGroupNonUniformIMul.

Usage: python3 apply-integer-subgroup-product.py /path/to/clspv
"""
import pathlib
import sys

CALL = '  auto &func_info = Builtins::Lookup(Call->getCalledFunction());\n'
WRITER = '    case spv::OpGroupNonUniformIAdd:\n'
WRITE_PRODUCT = '    case spv::OpGroupNonUniformIMul:\n'
LOWERING = '''  // metal2vk: integer multiplication is associative modulo 2^32.
  const uint32_t M2vProductOp = StringSwitch<uint32_t>(Call->getCalledFunction()->getName())
      .Case("m2v_subgroup_product_u32", spv::GroupOperationReduce)
      .Case("m2v_subgroup_product_inclusive_u32", spv::GroupOperationInclusiveScan)
      .Case("m2v_subgroup_product_exclusive_u32", spv::GroupOperationExclusiveScan)
      .Default(~0u);
  if (M2vProductOp != ~0u) {
    addCapability(spv::CapabilityGroupNonUniform);
    addCapability(spv::CapabilityGroupNonUniformArithmetic);
    SPIRVOperandVec Ops;
    Ops << Call->getType() << getSPIRVInt32Constant(spv::ScopeSubgroup)
        << M2vProductOp << Call->getArgOperand(0);
    return addSPIRVInst(spv::OpGroupNonUniformIMul, Ops);
  }

'''


def main():
    path = pathlib.Path(sys.argv[1]) / 'lib/SPIRVProducerPass.cpp'
    text = path.read_text(encoding='utf-8')
    if LOWERING in text and WRITE_PRODUCT in text:
        print('integer subgroup product lowering already present')
        return
    if text.count(CALL) != 1 or text.count(WRITER) != 1 or LOWERING in text or WRITE_PRODUCT in text:
        sys.exit('integer subgroup product: expected unpatched producer call and writer anchors')
    path.write_text(text.replace(CALL, LOWERING + CALL, 1).replace(WRITER, WRITER + WRITE_PRODUCT, 1),
                    encoding='utf-8')
    print('patched', path)


if __name__ == '__main__':
    main()
