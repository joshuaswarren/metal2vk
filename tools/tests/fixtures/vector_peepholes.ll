; Equivalent reference forms at the LLVM level. The actual pass runs on SPIR-V,
; so opt verifies the reference forms but is not responsible for the rewrite.
define <4 x i32> @before(<4 x i32> %a, <4 x i32> %b) {
  %x0 = extractelement <4 x i32> %a, i32 3
  %x1 = extractelement <4 x i32> %b, i32 0
  %x2 = extractelement <4 x i32> %a, i32 1
  %x3 = extractelement <4 x i32> %b, i32 2
  %v0 = insertelement <4 x i32> poison, i32 %x0, i32 0
  %v1 = insertelement <4 x i32> %v0, i32 %x1, i32 1
  %v2 = insertelement <4 x i32> %v1, i32 %x2, i32 2
  %v3 = insertelement <4 x i32> %v2, i32 %x3, i32 3
  %as.float = bitcast <4 x i32> %v3 to <4 x float>
  %as.int = bitcast <4 x float> %as.float to <4 x i32>
  ret <4 x i32> %as.int
}

define <4 x i32> @after(<4 x i32> %a, <4 x i32> %b) {
  %shuffled = shufflevector <4 x i32> %a, <4 x i32> %b, <4 x i32> <i32 3, i32 4, i32 1, i32 6>
  ret <4 x i32> %shuffled
}
