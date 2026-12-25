; Self-check input for sweep/tests/run.py: the bfloat_to_i16 pass must survive the constant spellings the
; clang 23 front end and opt emit around kernels that use numeric_limits. The -inf / +inf / nan operands came
; from omlx_gdn_verify_main_replay (fcmp against numeric_limits<half>::infinity()), the bare integer phi
; incoming is the clang 23 spelling that clspv's LLVM parser rejects before the pass respells it. The phi, select and store
; of +inf are MLX's bfloat scans (the identity of min): the sign is part of the literal, and `i16 +32640` does not parse. The
; +qnan phi is the same scans' logaddexp; +snan and -nan with a payload are the other NaN spellings LLVM 23 prints.
target datalayout = "e-p:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-G1"
target triple = "spir"

define spir_kernel void @bf_consts(bfloat %x, ptr addrspace(1) %out, i32 %n, ptr addrspace(1) %bout) {
entry:
  %c1 = fcmp oeq bfloat %x, -inf
  %c2 = fcmp oeq bfloat %x, +inf
  %c3 = fcmp ord bfloat %x, nan
  %c4 = fcmp ogt bfloat %x, 0xH8080
  %s = select i1 %c1, bfloat -inf, bfloat 0.000000e+00
  br label %loop

loop:
  %acc = phi float [ 0, %entry ], [ %next, %loop ]
  %least = phi bfloat [ +inf, %entry ], [ %pick, %loop ]
  %q = phi bfloat [ +qnan, %entry ], [ %q2, %loop ]
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %pick = select i1 %c4, bfloat %least, bfloat +inf
  %q1 = select i1 %c4, bfloat %q, bfloat +snan(0x1)
  %q2 = select i1 %c3, bfloat %q1, bfloat -nan(0x3F)
  %w = fpext bfloat %s to float
  %next = fadd float %acc, %w
  %inext = add i32 %i, 1
  %more = icmp slt i32 %inext, %n
  br i1 %more, label %loop, label %exit

exit:
  %c = and i1 %c4, %c3
  %r = select i1 %c, float %next, float 0x7FF0000000000000
  store float %r, ptr addrspace(1) %out, align 4
  store bfloat +inf, ptr addrspace(1) %bout, align 2
  %bnext = getelementptr inbounds i16, ptr addrspace(1) %bout, i32 1
  store bfloat %pick, ptr addrspace(1) %bnext, align 2
  %bq = getelementptr inbounds i16, ptr addrspace(1) %bout, i32 2
  store bfloat %q, ptr addrspace(1) %bq, align 2
  ; one value in every lane of a bfloat vector: the front end adds it to a zero vector
  %zero = fpext <4 x bfloat> zeroinitializer to <4 x float>
  %one = insertelement <4 x float> poison, float %r, i32 0
  %every = shufflevector <4 x float> %one, <4 x float> poison, <4 x i32> zeroinitializer
  %sum = fadd <4 x float> %zero, %every
  %nsum = fptrunc <4 x float> %sum to <4 x bfloat>
  %bv = getelementptr inbounds i16, ptr addrspace(1) %bout, i32 4
  store <4 x bfloat> %nsum, ptr addrspace(1) %bv, align 2
  ; a bfloat <-> double conversion rides through float; a same-width bitcast to i16 is a copy, not a same-type bitcast
  %dw = fpext bfloat %s to double
  %dn = fptrunc double %dw to bfloat
  %bc = bitcast bfloat %dn to i16
  %bn3 = getelementptr inbounds i16, ptr addrspace(1) %bout, i32 3
  store i16 %bc, ptr addrspace(1) %bn3, align 2
  ret void
}
