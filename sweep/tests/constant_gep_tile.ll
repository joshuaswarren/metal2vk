; A quantized tile loop: two divergent dequant paths use the same scale
; field, while the per-tile field, device view and output index stay in-loop.
target datalayout = "e-p:32:32-i64:64-v16:16-v32:32-v64:64-v128:128-G1"
target triple = "spir-unknown-unknown"

%Params = type { i32, i32, [64 x i32] }

define spir_kernel void @constant_tile(ptr addrspace(2) %params, ptr addrspace(1) %device,
                                      ptr addrspace(1) %out, i32 %tiles) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %valid = icmp ult i32 %i, %tiles
  br i1 %valid, label %choose, label %done
choose:
  %parity = and i32 %i, 1
  %even = icmp eq i32 %parity, 0
  br i1 %even, label %left, label %right
left:
  %left.scale = getelementptr inbounds %Params, ptr addrspace(2) %params, i32 0, i32 1
  %left.v = load i32, ptr addrspace(2) %left.scale, align 4
  %left.value = add i32 %left.v, %i
  br label %latch
right:
  %right.scale = getelementptr inbounds %Params, ptr addrspace(2) %params, i32 0, i32 1
  %right.v = load i32, ptr addrspace(2) %right.scale, align 4
  %right.value = xor i32 %right.v, %i
  br label %latch
latch:
  %path = phi i32 [ %left.value, %left ], [ %right.value, %right ]
  %tile.addr = getelementptr inbounds %Params, ptr addrspace(2) %params, i32 0, i32 2, i32 %i
  %device.addr = getelementptr inbounds i32, ptr addrspace(1) %device, i32 1
  %tile = load i32, ptr addrspace(2) %tile.addr, align 4
  %weight = load i32, ptr addrspace(1) %device.addr, align 4
  %sum = add i32 %path, %tile
  %projected = add i32 %sum, %weight
  %out.addr = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %i
  store i32 %projected, ptr addrspace(1) %out.addr, align 4
  %next = add i32 %i, 1
  br label %loop
done:
  ret void
}
