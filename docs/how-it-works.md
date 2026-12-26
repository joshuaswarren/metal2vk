# How metal2vk works

metal2vk turns a Metal compute kernel (`.metal` source) into a Vulkan 1.3 compute module (SPIR-V) with open source tools. It does not edit the kernel. This page is the long version of the five steps in the README.

## The pipeline

```
kernel.metal  +  cases/<name>.cl (a small entry wrapper)
        |
        |  clang --target=spir -x cl -cl-std=clc++2021
        |        -cl-ext=-__opencl_c_generic_address_space -O0 -Xclang -disable-O0-optnone -I include/
        v
   LLVM IR      then LLVM's inliner and SROA (no InstCombine), then a few small rewrites of the IR text
        |
        |  clspv -x ir --cl-std=CLC++2021 --fp16 --inline-entry-points --spv-version=1.5 --long-vector
        v
   SPIR-V       ->  spirv-val --target-env vulkan1.3  ->  vkCreateComputePipelines
```

The script `compile.sh OUTDIR [case ...]` runs the whole chain for the kernels in `cases/`. The tool `tools/m2v-compile` runs it for one Metal file and caches the result. See [m2v-compile.md](m2v-compile.md). The script `syntax-check.sh` runs only the clang front end. That is the fast loop when you extend the shim. The driver `sweep/m2v_sweep.py` runs every kernel of the uzu and TensorFold sources through the chain and keeps a table. See [coverage.md](coverage.md).

## Why these choices

clang is the front end, not clspv's own. C++ for OpenCL with the generic address space switched off makes the implicit `this`, unqualified pointers and references private. That is what Metal's `thread` means. It is the only way uzu's `thread`-qualified methods and constructors compile. The shim defines `thread` as nothing.

The IR stays typed on purpose. clang's InstCombine rewrites `getelementptr float` into byte-offset `getelementptr i8` forms. clspv's pointer passes then lose the element type. A `float2` fragment load became eight byte loads per lane, and an 8x8 tile matmul ran 4x slower (11264 us against 2651 us for 1024^3 f32 on the M1 Max, 2026-10-09; the route comparison table in [bench-status.md](bench-status.md), first stated in commit 85689c9). uzu's `Gemm` ended in an `OpPhi` of a float pointer and a `[4 x i8]` pointer that fails validation. At -O0 clang marks every function `noinline`. Dropping that and running LLVM's inliner plus SROA (without InstCombine) keeps the types. The route needs `opt` from the same LLVM as clang, and `OPT=` selects it. The variable `M2V_OPT` overrides the flags. The old `clang -O2` route is `M2V_OPT="-O2 -fno-slp-vectorize -fno-vectorize -mllvm -inline-threshold=100000"`.

Entry points come from a wrapper. A kernel's grid, threadgroup size, optional buffers and specialization values are annotations in the Metal source. uzu uses `AXIS`, `GROUPS`, `THREADS`, `SPECIALIZE` and `OPTIONAL`. TensorFold uses attributes and `host_name` instantiations. The sweep driver reads them. The files `cases/*.cl` are hand-written wrappers for the kernels used by the tests.

## IR rewrites between clang and clspv

Some shapes in the IR that clang produces cannot be lowered by clspv. Small scripts in `sweep/` rewrite them. They do nothing unless a module has the shape. The scripts are `bfloat_to_i16.py` (clspv rejects LLVM's `bfloat` type), `flatten_single_member_structs.py`, `memcpy_mixed_as.py`, `promote_ptr_arrays.py` and `pointer_phi_to_index.py`. The last one turns loops that advance a pointer through a phi into an integer index plus indexed addressing. The driver `sweep/m2v_sweep.py` and `compile.sh` run them.

`M2V_DEFS=-DM2V_PACKED_GEMV` opts into `packed_gemv_memory.py` in the sweep and `tools/m2v-compile`.
It forms aligned `<2 x i16>` / `<4 x i8>` storage-buffer accesses for fully covered words, so the shader can pull two Q4 nibble packs
or four Q8 values with one load. LLVM MemorySSA LICM can then move invariant weights out of a token loop when safe.
The pass requires an aligned argument and a consistent vector view of the entire argument; it leaves partial groups, mixed scalar
accesses, device-coherent kernels, and physical storage buffers unchanged. Buffer byte layout and the default recipe do not change.

Two more are for single shapes:

- `mul_overflow_check.py`: `ulong(a) * b > 0xFFFFFFFF`. LLVM's InstCombine, which clspv runs, folds the check to `llvm.umul.with.overflow.i32`, and clspv has no lowering for it. The product of two 32-bit numbers passes 2^32 - 1 exactly when its upper half is not 0, so the pass compares `mul_hi(a, b)` with 0. clspv lowers that to `OpUMulExtended`.
- `threadgroup_vectors_to_scalars.py`: `threadgroup bfloat4 tg[64]` that the kernel also addresses by element (`(threadgroup bfloat*)(tg + i) + lane`). clspv writes an `OpAccessChain` with one index too many. The array becomes one of 16-bit values, with every address at the same byte.

## clspv patches

clspv is patched in `clspv-patches/`. The scripts are idempotent and tested against clspv `f2b01dd6dce7058585eb4bcdb5326997cfeebfd4`. The script `tools/apply-clspv-patches.sh /path/to/clspv` applies them in the order the CI workflow uses. Each script's docstring says what it fixes and why. They fall into four groups.

The first group is cooperative matrix. A builtin `m2v_mma_f32` (and a half-input variant) lowers to `OpCooperativeMatrixMulAddKHR`. The group also adds the capability and the Vulkan memory model it requires. It drops the `Coherent` decoration that the memory model bans.

The second group is spec constants and a version marker. The `__m2v_spec_*` globals become specialization constants. A no-op `--m2v-spec-constants` option lets the host toolchain check that its clspv knows this protocol. An unpatched clspv rejects the flag.

The third group is the pointer passes. These are fixes in clspv's `SimplifyPointerBitcastPass`, the implicit-cast folds and the producer. Pointer arithmetic that came from C++ templates ends as valid typed access chains. Every give-up path prints `M2V-GIVEUP`. The sweep and `compile.sh` refuse any module whose clspv log contains it. A pass that gives up leaves a half rewritten module.

The fourth group is structured control flow. It covers a nested loop whose exit is the enclosing loop's latch, and merge and continue blocks that must not coincide. The module then passes the structured-CFG rules of `spirv-val`.

## The shim

```
include/
  metal_stdlib                 the shim: address spaces and fixed-width ints, type traits, vec<T,N> (a native ext_vector for
                               arithmetic types), bfloat, as_type, barriers, math (metal::, fast::, precise::),
                               simd_* (sub_group_* builtins), simdgroup_matrix<T,8,8> and simdgroup_multiply_accumulate
  m2v_extra.h, m2v_vec_ctors.h   additions found by the sweep; the vector constructors are generated by gen-shim-extras.py
  MetalPerformancePrimitives/  Metal 4 tensor operations (mpp::tensor_ops, matmul2d) emulated with the cooperative matrix path
                               and plain loops
  metal_simdgroup, metal_atomic, ...   umbrella headers that forward to metal_stdlib (make-header-stubs.sh)
cases/        one wrapper per translated kernel: includes the .metal file, declares the OpenCL entry
probes/       small experiments (cooperative matrix lane layout, noinline behaviour)
sweep/        the bulk driver, the IR rewrites, the coverage gate and the run stage
host/         a host layer that gives Metal-style host code (buffers, queues, pipelines) on Vulkan; see host/DESIGN.md
```

### Address spaces and `thread`

| Metal | shim |
| --- | --- |
| `device T*` | `__global T*` |
| `threadgroup T*` | `__local T*` |
| `constant T&` | `__constant T&` |
| `thread` | nothing (private by default) |

#### A struct copied out of `constant` memory

Metal copies a struct out of any address space. A kernel reads its arguments through `constant Args& args` and passes them to a helper that takes `Args` by value, or keeps one record of a table: `const Slot s = slots[i];` with `constant Slot* slots`.

C++ for OpenCL has no such copy. The implicit copy constructor and the implicit assignment take a reference to private memory, and a reference to `__constant` memory does not convert to it. The struct cannot be given a constructor that does: with one it is no longer an aggregate, and `Slot s = {1, 2};` stops compiling.

So the driver asks clang where the copies are. When a compile fails on one, it compiles again with `-fdiagnostics-print-source-range-info`, which prints the source range of each expression that could not be copied. `sweep/constant_copy.py` wraps each of them in the shim's `m2v_constant_value()`, which reads the object's bytes (`__builtin_bit_cast`), and the driver compiles the text again.

| the kernel writes | the driver compiles |
|---|---|
| `helper(args, x)` | `helper(m2v_constant_value(args), x)` |
| `const Slot s = slots[i];` | `const Slot s = m2v_constant_value(slots[i]);` |
| `return slots[i];` | `return m2v_constant_value(slots[i]);` |
| `s = slots[i];` | `s = m2v_constant_value(slots[i]);` |
| `Slot s{slots[i]};` | `Slot s{m2v_constant_value(slots[i])};` |

clang reports one failed copy per call, so a call with two such arguments takes two rounds; the driver stops after 8.

The pass acts only on this diagnostic, and only where clang locates it in the kernel's own text. A lambda that captures such an object by copy is left as the error it is: the range clang gives is the capture, which is not an expression. If a round brings a new error to an expression it wrapped, the round is undone and the entry fails with the error it had. That is what happens to a struct with a copy constructor of its own, which `__builtin_bit_cast` refuses.

`cases/constant_struct_copy.metal` has the copies, and `tools/tests/test_constant_struct_copy.py` checks it.

#### A conditional between two objects of one class

Metal's `c ? a : b` has the value of the operand it picks. Kernels pick between a struct in device memory and one in thread memory:

```metal
const bfloat4 lo = (row < rows) ? *(const device bfloat4*)(x + k) : zero;
```

In C++ for OpenCL two operands of one class in different address spaces have no common type. A number or a builtin vector is read into a value first, and a class is not; the shim's `bfloat4` is a class. clang reports `incompatible operand types ('const __global bfloat4' and 'const __private bfloat4')` with the range of each operand.

The same pass wraps them, in the same rounds. An operand whose type names an address space or `const` is an object, and it gets `m2v_constant_value()`; an operand that is already a value (`bfloat4(bfloat(0.0f))`) is left. Both are then values of the class, and only the one that is picked is read.

The pass leaves a conditional between two classes, between pointers into two address spaces, and one that a macro writes: for that one clang gives the macro's call as the range of both operands, and there is no operand in the text to wrap.

### bfloat as the Qwen4 and Inkling kernels write it

| the kernel writes | what the translation does |
|---|---|
| `0.0bf`, a literal of type bfloat | clang has no such suffix. The driver rounds the decimal to the nearest bfloat, once, and writes its bits: `numeric_limits<bfloat>::from_bits(0x0000)`. Through a float literal the value would be rounded twice: `1.0039063bf` is nearer to 1.0078125 than to 1.0, and the float nearest to it is exactly between the two |
| `bfloat4(bfloat(0.0f))`, one scalar for every element | a constructor of the shim's `bfloat2`, `bfloat3` and `bfloat4`. A vector argument still converts element by element |
| `frag<bfloat>(lo, hi)` with `template <typename T> using frag = vec<T, 8>;` | Apple's `vec` is a class with constructors; the shim's alias names an OpenCL vector, which has none. The driver routes a call with two arguments or more through `m2v::mk`, as it does for `float4(...)`, also behind a namespace (`tfp::frag<bfloat>(lo, hi)`) and as a declaration (`const tfp::frag<bfloat> b0(lo, hi);`). `m2v::mk` takes the shim's bfloat vectors as arguments. A cast of one argument (`frag<float>(0)`) is left as it is: clang takes it |
| `*reinterpret_cast<device const packed_ushort4*>(w + k)` | `packed_ushort4` and `packed_uint2` are aligned to their element, as in Metal, so the read is valid at any element |
| `frexp(a, ex)` with `int ex`, `modf(a, whole)` | Metal gives the second result through a reference, OpenCL through a pointer. The shim has the reference overloads; `frexp(a, &ex)` stays OpenCL's |

`cases/bfloat_forms.metal` has all of them, and `tools/tests/test_bfloat_forms.py` checks it.

### Packed vectors and tables of vectors

A packed vector has the alignment of its element in Metal. `struct { float scale; packed_float2 origin; }` holds `origin` at byte 4. An OpenCL vector is aligned to its size, which would put it at byte 8, and a host that fills the struct by Metal's rules would then be read wrong without any error. The shim's packed types say their alignment, the named ones (`packed_float2`, `packed_half4` and so on) and the template `packed_vec<T, N>` alike. `bfloat3` has 8 bytes, the size of `half3`.

A packed vector of three is an array of three elements in a class, because the vector has the size of four. `packed_half3` has 6 bytes and `packed_float3` 12. It converts to and from the plain vector, which has the arithmetic: `float3(p[i]) * 2.0f`, `p[i] = v`, `p[i][2] = x`. Two forms Metal takes do not compile: `p[i].x`, and an operator without the conversion (`p[i] * 2.0f`).

`bfloat2`, `bfloat3` and `bfloat4` keep the alignment of one bfloat, where Metal gives them 4, 8 and 8 bytes. Kernels load them from pointers at any element, and the smaller alignment is true for all of them. A struct that a host fills and that holds a `bfloat4` after a smaller member needs explicit padding.

The constructors (`uint2(a, b)`) are `constexpr`, so a table of vectors at program scope is a constant. That holds for numbers as arguments, not for shorter vectors (`uint4(uint2(a, b), c, d)`).

`tools/tests/test_layouts.py` checks this section.

### Moving a value between lanes

Every lane takes part in a shuffle. `simd_shuffle_and_fill_up(x, f, d)` gives lane `l` the value of lane `l - d`, and the shift goes on in the filling: the first `d` lanes get the `f` of the last `d` lanes, not their own. So every lane reads the lane a rotation reads, and that lane hands out its `x` or its `f`. If it does not run, the reader keeps its own `f`. A shuffle also must not stand in a branch: in `l >= d ? shuffle(x, l - d) : f`, the first `d` lanes do not enter it, and lane `d` reads lane 0 from there. SPIR-V leaves the result of a shuffle from an inactive lane undefined, and `spirv-val` does not see it. The shim gives a lane without a source its own index, shuffles in all lanes and picks afterwards. The same holds for the fill down and the rotations.

A bfloat changes lanes as its 16 bits in a 32-bit integer, so a NaN keeps its payload.

clspv has no bitwise subgroup reduction. `simd_or`, `simd_and` and `simd_xor` are eight `sub_group_reduce_add`, one for each bit of a byte: a byte of the sum counts the lanes that have the bit. An addition skips inactive lanes, as Metal's functions do. A butterfly of shuffles would read them.

clspv has no subgroup product and no quad operation either, and an addition does not give them. `simd_product`, the prefix products, `quad_sum`, `quad_max` and `quad_min` ask for the ballot of the running lanes first. The products are a butterfly of shuffles when every lane runs, and otherwise a loop over the lanes that do. A quad reduction folds in the neighbour, then the other pair by whichever of its two lanes runs. With all lanes running the additions and multiplications are the same ones in the same order as without the ballot.

`cases/subgroup_lanes.metal` has all of these, and `tools/tests/test_subgroup_lanes.py` runs one thread per lane, in which a shuffle that only some lanes reach, or that reads a lane that has returned, is an error.

### A threadgroup array declared inside a block

OpenCL allows a `__local` variable only at the top of a kernel. Metal allows a `threadgroup` variable in any block, and one declaration is one array, shared by every pass through the block. The driver moves each such declaration to the top of the kernel, which keeps exactly that array.

The size may be written with a template argument in parentheses: `threadgroup float part[(NSG - 1) * 8 * 32];`. For `NSG = 1` that is an array of no elements, inside the branch that only `NSG > 1` takes. Metal accepts it; OpenCL has no array of no elements, also not in a branch that is never taken. The driver gives it one element. No index of the Metal array is valid, so nothing a valid kernel does reads or writes that element.

A `threadgroup` variable with an initializer (`threadgroup uint is_last = 0u;`) is left as the error clang reports. Whether Metal stores the value once for the threadgroup or once in every thread that passes is not settled here, and the two need different code.

`cases/threadgroup_block.metal` has both instances, and `tools/tests/test_threadgroup_block.py` checks them.

### simdgroup_matrix

The type `simdgroup_matrix<T,8,8>` keeps Apple's per-lane fragment layout. It has two elements per lane. The row is `(lane>>4&1)*4 + (lane>>1&3)` and the first column is `(lane>>3&1)*4 + (lane&1)*2`. uzu reads and writes `thread_elements()` directly, so the layout has to match. The 8x8 `VK_KHR_cooperative_matrix` fragment of Honeykrisp has the same layout for the accumulator, A and B uses. The script `probes/layout-run.py` checks all 32 lanes. So `simdgroup_multiply_accumulate` lowers to one `OpCooperativeMatrixMulAddKHR` with no data movement beyond element access. Without cooperative matrix, define `M2V_NO_COOPMAT`. The shim then emulates the multiply with subgroup shuffles. On the 8x8 tile matmul that is 27x slower: 0.81 TFLOP/s with the cooperative matrix path, 0.03 TFLOP/s with shuffle emulation ([measurements.md](measurements.md)). The first README had stated about 30x a day before that table landed (2026-10-09, commit 1d71a7e).

### Metal 4 tensor operations

A tensor may have its extents in its type: `tensor<device bfloat, extents<int, 128, 64>, tensor_inline>`. The shim's `extents` takes numbers only. A slice of such a tensor has `dextents`, since a slice at an offset is smaller. `cases/static_extents.metal` compares one product through both.

The header `include/MetalPerformancePrimitives/MetalPerformancePrimitives.h` emulates `mpp::tensor_ops` (`tensor`, `dextents`, `matmul2d`, cooperative tensors). It uses the layout that MLX's NAX kernels, uzu and TensorFold pack for. Kernels written for the other (strict) hardware layout translate to valid SPIR-V, but their results land permuted. The header says which. See [coopmat-shapes.md](coopmat-shapes.md) for the cooperative matrix shapes the driver offers.

### Device coherence: fences and `coherent(device)`

Some kernels hand data from one threadgroup to another in a single dispatch: every threadgroup writes its part, counts itself on an atomic counter, and the one that arrives last reads all the parts. Metal needs two things for that, and each has a Vulkan counterpart.

| Metal | module |
|---|---|
| `atomic_thread_fence(flags, order, scope)` | `OpMemoryBarrier`, with scope Device, Workgroup or Subgroup. A fence with `thread_scope_thread` is nothing. |
| `coherent(device)` on a buffer | the `Coherent` decoration on the buffer's variable |

A fence does not wait for other threads, and kernels take one in a single thread (`if (last) atomic_thread_fence(...)`). The shim used to lower it to `barrier()`, a control barrier. A control barrier that part of a threadgroup never reaches is undefined, so that was wrong for these kernels.

The shim drops `coherent(...)` from the declaration, since OpenCL has no such qualifier. The sweep reads it from the entry's parameters and `sweep/spv_coherent.py` decorates the buffer after clspv. clspv already decorates a buffer that the kernel both reads and writes; the pass also covers one the kernel only reads or only writes. The row's `coherent` field names the arguments and says what the module carries. Three kinds of module do not carry it, and the field says `not expressed` with the reason:

- a module with the Vulkan memory model (the cooperative-matrix modules), which has no `Coherent`;
- a 64-bit module whose buffers are addresses, which has no buffer variable;
- `coherent(system)`, coherence with the CPU, which a Vulkan module cannot state.

`cases/coherent_device.metal` is the handoff, and `tools/tests/test_coherent_device.py` checks it. `M2V_NO_COHERENT=1` leaves the module as clspv wrote it.

## Running a kernel

The runner must follow the clspv conventions. The file `m2v-run.c` does.

Kernel arguments become storage buffers on set 0, with the binding equal to the argument order. Plain-old-data arguments go to push constants after a 16 byte block of group and region offsets (zeros). The workgroup size is spec constants 0 to 2 with default (1,1,1). Set them from the reflection (`PropertyRequiredWorkgroupSize`) or from the kernel's `reqd_work_group_size`. Enable `VK_KHR_cooperative_matrix` and its feature when the module uses it.

clspv drops unused arguments, so bindings and push offsets differ per module. The script `compile.sh` writes a reflection JSON next to every module. The test drivers bind from it.
