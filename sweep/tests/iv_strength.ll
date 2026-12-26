; Self-check input for sweep/tests/run.py: clang -O0 GEMM address math pays an integer
; multiply per iteration (`i * K` for the row base, `i * 64` for the tile base). The
; iv_strength pass must turn each mul on the canonical %i recurrence into a stepping phi
; plus one add (init 0 folds, step 1*factor folds to the factor), collapse the
; single-incoming %out exit phi to %acc.next2 — and leave the used non-IV %tile multiply,
; the float accumulator phi and both fadds byte for byte.
target datalayout = "e-p:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-G1"
target triple = "spir"

define spir_kernel void @gemm(ptr addrspace(1) %a, ptr addrspace(1) %b, i32 %k) {
entry:
  %tile = mul i32 %k, 4
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %acc = phi float [ 0.000000e+00, %entry ], [ %acc.next, %loop ]
  %off.a = mul i32 %i, %k
  %pa = getelementptr float, ptr addrspace(1) %a, i32 %off.a
  %va = load float, ptr addrspace(1) %pa, align 4
  %off.b = mul i32 %i, 64
  %pb = getelementptr float, ptr addrspace(1) %b, i32 %off.b
  %vb = load float, ptr addrspace(1) %pb, align 4
  %acc.next = fadd float %acc, %va
  %acc.next2 = fadd float %acc.next, %vb
  %i.next = add i32 %i, 1
  %more = icmp ult i32 %i.next, %k
  br i1 %more, label %loop, label %done
done:
  %out = phi float [ %acc.next2, %loop ]
  store float %out, ptr addrspace(1) %a, align 4
  store i32 %tile, ptr addrspace(1) %b, align 4
  ret void
}
