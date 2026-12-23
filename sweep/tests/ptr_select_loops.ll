; A select between two threadgroup arrays, read in the three places a loop makes different: straight-line code, a loop
; header, and a loop latch. Vulkan has no OpSelect on Workgroup pointers, so clspv-patches/apply-producer-ptr-select.py turns
; each load into a two-armed branch. That branch has to merge where its arms meet, must not share a block with OpLoopMerge
; (TensorFold's fz_gdn: "Selection must be structured"), and must not merge into the loop's continue target. The barriers keep
; the loads where they are.
target datalayout = "e-p:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-G1"
target triple = "spir"

@a = internal addrspace(3) global [16 x i32] undef, align 4
@b = internal addrspace(3) global [16 x i32] undef, align 4

declare dso_local spir_func void @_Z7barrierj(i32 noundef)

define dso_local spir_kernel void @ptr_select_loops(
    ptr addrspace(1) noundef align 4 %out, i32 noundef %n) #0 {
entry:
  %slot = and i32 %n, 15
  %a.slot = getelementptr inbounds [16 x i32], ptr addrspace(3) @a, i32 0, i32 %slot
  %b.slot = getelementptr inbounds [16 x i32], ptr addrspace(3) @b, i32 0, i32 %slot
  store i32 %n, ptr addrspace(3) %a.slot, align 4
  store i32 %slot, ptr addrspace(3) %b.slot, align 4
  call spir_func void @_Z7barrierj(i32 noundef 1)
  %bit = and i32 %n, 16
  %pick = icmp ne i32 %bit, 0
  %p = select i1 %pick, ptr addrspace(3) @a, ptr addrspace(3) @b
  %first.ptr = getelementptr inbounds [16 x i32], ptr addrspace(3) %p, i32 0, i32 %slot
  %first = load i32, ptr addrspace(3) %first.ptr, align 4
  call spir_func void @_Z7barrierj(i32 noundef 1)
  br label %header

header:                                             ; preds = %entry, %latch
  %i = phi i32 [ 0, %entry ], [ %i.next, %latch ]
  %acc = phi i32 [ %first, %entry ], [ %acc.next, %latch ]
  %h.idx = and i32 %i, 15
  %h.ptr = getelementptr inbounds [16 x i32], ptr addrspace(3) %p, i32 0, i32 %h.idx
  %h.val = load i32, ptr addrspace(3) %h.ptr, align 4
  %go = icmp ult i32 %h.val, %n
  br i1 %go, label %latch, label %exit

latch:                                              ; preds = %header
  call spir_func void @_Z7barrierj(i32 noundef 1)
  %l.idx = xor i32 %h.idx, 1
  %l.ptr = getelementptr inbounds [16 x i32], ptr addrspace(3) %p, i32 0, i32 %l.idx
  %l.val = load i32, ptr addrspace(3) %l.ptr, align 4
  %acc.next = add i32 %acc, %l.val
  %i.next = add i32 %i, 1
  br label %header

exit:                                               ; preds = %header
  store i32 %acc, ptr addrspace(1) %out, align 4
  ret void
}

attributes #0 = { convergent mustprogress norecurse nounwind }
