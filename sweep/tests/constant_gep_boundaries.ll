target datalayout = "e-p:32:32-i64:64-v16:16-v32:32-v64:64-v128:128-G1"
target triple = "spir-unknown-unknown"

%Params = type { i32, [64 x i64] }

define spir_func i32 @nested(ptr addrspace(2) %cfg, i32 %limit) {
entry:
  br label %outer
outer:
  %o = phi i32 [ 0, %entry ], [ %o.next, %outer.latch ]
  br label %inner
inner:
  %i = phi i32 [ 0, %outer ], [ %i.next, %inner ]
  %record = getelementptr inbounds %Params, ptr addrspace(2) %cfg, i32 0, i32 1
  %always = getelementptr inbounds [64 x i64], ptr addrspace(2) %record, i32 0, i32 1
  %outer.idx = getelementptr inbounds [64 x i64], ptr addrspace(2) %record, i32 0, i32 %o
  %inner.idx = getelementptr inbounds [64 x i64], ptr addrspace(2) %record, i32 0, i32 %i
  %v0 = load i32, ptr addrspace(2) %always, align 4
  %v1 = load i32, ptr addrspace(2) %outer.idx, align 4
  %v2 = load i32, ptr addrspace(2) %inner.idx, align 4
  %v3 = xor i32 %v0, %v1
  %v4 = add i32 %v3, %v2
  %i.next = add i32 %i, 1
  %i.more = icmp ult i32 %i.next, %limit
  br i1 %i.more, label %inner, label %outer.latch
outer.latch:
  %o.next = add i32 %o, 1
  %o.more = icmp ult i32 %o.next, %limit
  br i1 %o.more, label %outer, label %end
end:
  ret i32 %v4
}

; An opaque pointer and an index are not enough to identify a typed GEP.
; Keep different strides and different poison-generating flags separate.
define spir_func i32 @typed(ptr addrspace(2) %cfg, i32 %n) {
entry:
  %word = getelementptr i32, ptr addrspace(2) %cfg, i32 %n
  br label %loop
loop:
  %wide = getelementptr i64, ptr addrspace(2) %cfg, i32 %n
  %bounded = getelementptr inbounds i32, ptr addrspace(2) %cfg, i32 %n
  %matching = getelementptr i32, ptr addrspace(2) %cfg, i32 %n
  %a = load i32, ptr addrspace(2) %wide, align 4
  %b = load i32, ptr addrspace(2) %bounded, align 4
  %c = load i32, ptr addrspace(2) %matching, align 4
  %s = add i32 %a, %b
  %r = xor i32 %s, %c
  %again = icmp eq i32 %r, 0
  br i1 %again, label %loop, label %out
out:
  ret i32 %r
}

; A guard can reach the exit directly and is not a dedicated preheader.
define spir_func i32 @guarded(ptr addrspace(2) %cfg, i1 %enter) {
entry:
  br i1 %enter, label %loop, label %out
loop:
  %guarded.addr = getelementptr i32, ptr addrspace(2) %cfg, i32 1
  %v = load i32, ptr addrspace(2) %guarded.addr, align 4
  %again = icmp eq i32 %v, 0
  br i1 %again, label %loop, label %out
out:
  %result = phi i32 [ 0, %entry ], [ %v, %loop ]
  ret i32 %result
}
