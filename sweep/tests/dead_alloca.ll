; Self-check input for sweep/tests/run.py: the typed-GEP route leaves clang -O0
; temporaries in the module — a slot only ever written or scoped by lifetime markers
; (dead private memory clspv still allocates and emits), and the generic-address-space
; round trip around a `this` pointer (two OpBitcast/address-space ops for no value).
; dead_alloca.py must remove exactly those: %tmp with its whole cone, and %r/%q fold to
; %buf. %live is read, so it and its stores must stay byte for byte.
target datalayout = "e-p:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-G1"
target triple = "spir"

declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)

define spir_kernel void @dead_slot(ptr addrspace(1) %buf, i32 %n) {
entry:
  %tmp = alloca [4 x float], align 16
  call void @llvm.lifetime.start.p0(i64 16, ptr %tmp)
  %g = getelementptr inbounds [4 x float], ptr %tmp, i32 0, i32 1
  %acc = fadd float 1.000000e+00, 2.000000e+00
  store float %acc, ptr %g, align 4
  call void @llvm.memset.p0.i64(ptr %tmp, i8 0, i64 16, i1 false)
  call void @llvm.lifetime.end.p0(i64 16, ptr %tmp)
  %r = addrspacecast ptr addrspace(1) %buf to ptr addrspace(4)
  %q = addrspacecast ptr addrspace(4) %r to ptr addrspace(1)
  %live = alloca float, align 4
  store float 3.000000e+00, ptr %live, align 4
  %v = load float, ptr %live, align 4
  store float %v, ptr addrspace(1) %q, align 4
  ret void
}
