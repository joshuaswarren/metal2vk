# m2v-compile

`tools/m2v-compile` is the command line front door over the metal2vk pipeline: one assembled Metal kernel file in,
Vulkan SPIR-V plus a reflection description out, through a content-addressed cache. A host (omarchy-mlx's C++
kernel compiler) runs it the way it runs glslang today: `fork`/`exec`, MSL text on disk, artifacts plus one status
number back out. The compile pipeline is exactly `sweep/m2v_sweep.py`'s (`compile_entry`); the reflection is
exactly `m2v-reflect.py`'s. This tool adds selection, the cache, timeouts and the exit-code contract, nothing
else: a module it produces is byte-identical to what the sweep produces for the same entry.

## Invocation

```
m2v-compile --msl FILE.metal --out DIR [--name KERNEL_NAME] [--cache DIR] [--timeout SEC] [--native-builtins none|fma] [--json]
```

| argument | meaning |
| --- | --- |
| `--msl FILE.metal` | the complete assembled MSL, exactly as mlx generates it: header text, then one or more `[[kernel]]` functions, or a template kernel with `template [[host_name("...")]] [[kernel]] decltype(f<A, B>) f<A, B>;` instantiations |
| `--out DIR` | receives the SPIR-V and reflection files on success; created before compilation; previous outputs remain after a failed invocation |
| `--name KERNEL_NAME` | the instantiation (host name) or kernel entry to select. Without it the file must hold exactly one entry |
| `--cache DIR` | cache directory; default `$M2V_CACHE_DIR`, else `$XDG_CACHE_HOME/m2v-compile`, else `~/.cache/m2v-compile` when `XDG_CACHE_HOME` is unset or empty |
| `--timeout SEC` | per-stage cap (clang, opt, clspv, spirv-val, reflection), default 120; a stage past the cap is killed and the run exits 4 |
| `--native-builtins none\|fma` | math options below; default `none` |
| `--json` | one JSON object on stdout describing the result |

The tool is a Python 3 script with no dependencies beyond the toolchain the sweep already needs (`clang`, `opt`,
the patched `clspv`, `spirv-tools`). Binaries come from the same environment as the sweep: `CLANG`, `OPT`,
`CLSPV`, `SPIRV_VAL`, `M2V_OPT`, `M2V_DEFS`, `M2V_INCLUDE`, `M2V_NATIVE_BUILTINS`.

Set `CLSPV` to an absolute executable path. The current fingerprint code opens that path to hash the binary.
A bare PATH name passes tool validation but fails fingerprinting when no matching file exists in the working directory.

## Workgroup read forwarding (opt-in)

`M2V_DEFS=-DM2V_FORWARD_WORKGROUP_READS` reuses scalar tile loads across complete,
straight-line workgroup fence phases when the allocation cannot escape and has
no store in either phase. A write invalidates the whole allocation, even when
its index differs. Volatile or otherwise specially ordered loads are not
forwarded. The pass leaves all barriers and stores in place.

The [lavapipe receipt](../bench/workgroup-reads-lavapipe-abba.json) measures a
synthetic repeated-read tile. It is software Vulkan timing, not physical GPU or
model throughput. This optimization is off by default.

## Math options

`--native-builtins none|fma` chooses how `fma()` is translated.

| value | result |
| --- | --- |
| `none` (default) | clspv wraps one fused instruction in a software fallback for special operands (subnormals, overflow) |
| `fma` | `fma` uses native GLSL Fma lowering: about 6x smaller disassembly for the measured one-`fma` kernel (95 against 615 lines), with no software special-case fallback |

Vulkan does not guarantee fused rounding for GLSL Fma. `fma` changes results wherever the device instruction and the software path disagree. Enable it per kernel, after
checking that kernel's operand range on each chip and driver you ship to; a kernel that passed says nothing about
another kernel, input range or chip. `m2v-test.py fma_domain` and `fma_general` (Tests, below) compare both recipes bit
for bit with an exact CPU fma on public boundary inputs:

- `fma_domain`: FP16 operands `a`, `b` and an FP32 addend on the 2^-48 lattice (`|c| <= 2^64`, nonzero exact result),
  the shape of an FP16 GEMV with an FP32 accumulator. There `a*b` is exact in FP32, so every correct implementation,
  fused or not, returns one correctly rounded add, and no subnormal or overflow can occur. The case refuses an input
  outside that domain.
- `fma_general`: FP32 boundaries (subnormal operands and results, signed zeros, overflow, rounding ties). It is a
  negative control and is expected to fail on hardware that flushes FP32 subnormals; it is never a tolerance pass.

Measured on an M1 (Mac mini, G13G B1) under Asahi Linux 7.2.12 with Honeykrisp Mesa 26.2.5 and with Mesa 26.3.0-devel
(git-e7631595df), identical bits on both: `fma_domain` 16 of 16 exact for both recipes; `fma_general` 9 of 16. All
7 failures have an FP32 subnormal operand or result, both recipes flush it to zero, and they differ from each other on
one triple (`2^-149 * 0.5 + 2^-149`: software `0x00000001`, native `0`). The driver reports
`shaderDenormPreserveFloat32 = false`, `shaderDenormFlushToZeroFloat32 = true`, and the modules request no
float-control execution mode, so the software fallback does not make subnormals exact on this device either. Other
chips and drivers are unmeasured.

Do not enable `fma` for kernels using the scalar `precise::rsqrt` refinement: its compensated residual depends on
default software-FMA semantics. See the [precise-rsqrt compatibility change](https://github.com/joshuaswarren/metal2vk/pull/103)
for its contract and measured hardware limits.

```
m2v-compile --msl k.metal --out out --native-builtins fma     # opt in
m2v-compile --msl k.metal --out out                           # default recipe, unchanged
```

The choice is in the cache key and recorded as `toolchain.native_builtins`, so the two never share an entry. An explicit
argument beats an inherited `M2V_NATIVE_BUILTINS`; with no argument the variable is the default. Any other value exits 2:
`error: --native-builtins must be 'none' or 'fma', not 'all'` (or `error: M2V_NATIVE_BUILTINS ...` when the variable holds it).
An empty argument is rejected; only an unset or empty variable means `none`. Adding the field changed every cache key
once, including the default recipe's: entries from an older `m2v-compile` are misses, not wrong hits.

### Widened FP16 accumulation (opt-in)

`M2V_DEFS=-DM2V_WIDENED_FP16_FMA` combines a single-use FP32 multiply and its
accumulating add into one `llvm.fmuladd` (GLSL `Fma` on Vulkan) when both
multiplicands are widened FP16 and the accumulator starts at zero or a
widened FP16 value. This serves finite FP16 GEMV and RMS inputs, including
vector accumulators. The product is exactly representable in FP32; the
accumulation order is unchanged. An arbitrary FP32 accumulator, strict
floating-point function, or BF16 product is not eligible.

This flag does not enable the `--native-builtins fma` recipe, and does not
change the lowering of calls in the compensated `precise::rsqrt` path.
The option separates compiler-cache entries.

### Packed subgroup relay (opt-in)

Use `M2V_DEFS=-DM2V_PACKED_SUBGROUP_RELAY` when a shader shuffles both 16-bit
halves of a packed `uint` from the same subgroup lane. The compiler can relay
the original word once and unpack it locally, including when the halfwords
carry FP16 or BF16 payloads. It does not move memory operations, combine
intra-invocation vector shuffles, or add a Vulkan capability.

See the [matched software Vulkan receipt](../bench/packed-relay-lavapipe-abba.json)
and `bench/packed_relay_abba.py`. Physical GPU throughput is not inferred from
the lavapipe timings. The pass is off by default.

### Native relative subgroup shuffles (opt-in)

For devices with compute subgroups and `VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT`, set
`M2V_DEFS=-DM2V_NATIVE_RELATIVE_SHUFFLE` when compiling with the patched clspv. This emits one native
relative shuffle for each FP32 `simd_shuffle_up` or `simd_shuffle_down`, including `float2` through
`float4`. The default path and non-FP32 overloads still use the portable absolute-index lowering.

Only consume results from active, in-range source lanes. Metal and the native SPIR-V operations leave
other lanes undefined; unlike the portable shim, the opt-in path does not substitute the caller's
value. Descending-offset GEMV reductions that only store lane zero's result meet this condition for
full subgroups. The recipe does not change the kernel's required subgroup size.

### Packed integer bitfield extraction (opt-in)

For shaders that unpack 32-bit words (for example, packed Q4 weights), set `M2V_DEFS=-DM2V_BITFIELD_EXTRACT`.
The SPIR-V post-pass combines eligible single-use shift/mask and sign-extension pairs into
`OpBitFieldUExtract` and `OpBitFieldSExtract` before validation. It leaves LLVM IR, loads, stores, and
floating-point operations unchanged, and adds no Vulkan capability requirement. `M2V_DEFS` separates
the compilation cache entries.

The `sweep` CI gate verifies the pre-pass LLVM IR, compares SPIR-V instruction counts on a captured MLX
Q4 GEMV, and checks signed and unsigned INT4 extraction bit-for-bit on lavapipe. The paired lavapipe timing
is a diagnostic, not a hardware performance claim or a pass/fail threshold.

## Independent Workgroup phases (opt-in)

Set `M2V_DEFS=-DM2V_FUSE_WORKGROUP_PHASES` to run a SPIR-V pass that schedules ready
Workgroup tile stores before an existing fence when those stores access independent,
non-escaping allocations. The pass leaves the producer and closing fences in place
and only rewrites straight-line runs where it can remove at least two full Workgroup
barriers. The default recipe is unchanged.

The [ABBA receipt](../bench/workgroup-phases-lavapipe-abba.json) records counts, bit
parity against a CPU reference, and Vulkan timestamps for synthetic multi-tile shaders
on Mesa lavapipe. It does not measure Apple Silicon or RADV hardware.

## Runtime-divisor integer division strength reduction (opt-in)

Set `M2V_DEFS=-DM2V_FAST_RUNTIME_DIV` to strength-reduce loop-invariant runtime
unsigned 32-bit `OpUDiv` and `OpUMod` operations in SPIR-V. For a non-constant
divisor `d` dominating a structured `OpLoopMerge` loop's unique unconditional
preheader (or reused across at least three distinct dividends in one straight-line
block), the pass hoists one reciprocal `m = OpUDiv(0xFFFFFFFF, d == 0 ? 1 : d)`
and lowers inner divisions and remainders to core SPIR-V `OpUMulExtended` plus a
single branchless remainder correction, sharing the product when both quotient
and remainder are computed for the same `(x, d)`. The pass requires no additional
SPIR-V capabilities, leaves compile-time constants and signed divisions intact,
and keeps the default recipe unchanged.

The [ABBA receipt](../bench/fast-div-lavapipe-abba.json) records counts, bit-exact
parity against a Python integer oracle (including boundary divisors `1`, `2^31 + 1`,
`2^32 - 1`, and a 0-trip loop with `d = 0`), and Vulkan timestamps on Mesa lavapipe.
It does not measure physical GPU or end-to-end model throughput.

### Shared-word subgroup votes (opt-in)

Set `M2V_DEFS=-DM2V_SUBGROUP_VOTE_FOLD` to combine multiple same-block tests
of subgroup bit presence on a shared `uint32` word into one `BitwiseOr Reduce`.
It recognizes direct `Any` and equivalent Boolean ballot-count or integer-sum
queries. The pass only uses capabilities already declared by the module; it
leaves isolated counts unchanged and does not cross a barrier, call, or block.
The recipe is off by default. See the [matched Vulkan software receipt](../bench/subgroup-vote-lavapipe-abba.json)
for the integer oracle, instruction counts and lavapipe ABBA; physical GPU timing
is not covered by that receipt.

## Mixed-radix shader addressing (opt-in)

Set `M2V_DEFS=-DM2V_FOLD_RADIX_ADDRESSES` to fold unsigned 32-bit address calculations
that split and then reconstruct the same flat index. This includes the
`((batch * heads + head) * tokens + token)` buffer index used by TurboQuant
score kernels. If another address still needs the batch/head row, those calculations
stay live. The pass does not change buffer layouts or accesses, and the default
recipe is unchanged.

The [ABBA receipt](../bench/spv-radix-lavapipe-abba.json) compares both SPIR-V variants
with Vulkan timestamps and an independent CPU reference for the shader fixture.
It measures Mesa lavapipe, not a physical GPU or end-to-end attention.

## Outputs

A successful invocation writes two files. It does not clear previous outputs or unrelated files from DIR:

- `<stem>.spv`: the SPIR-V module (SPIR-V 1.5, valid for Vulkan 1.3, `spirv-val --target-env vulkan1.3` clean).
- `<stem>.json`: the reflection. `m2v-reflect.py`'s module view verbatim (capabilities, extensions,
  `uses_cooperative_matrix`, `workgroup_size_spec_constant_ids`, `push_constant_regions`, `kernels`), plus:
  - `name` and `kernel`: the selected kernel; `kernel.args` is the argument list in kernel-argument order, each
    with `ordinal`, `kind` (`storage_buffer`, `uniform_buffer`, `pod_push_constant`, `workgroup_memory`), `set`
    and `binding` for buffers, `offset` and `size` for push-constant POD, `spec_id` and `elem_size` for
    workgroup memory, and the Metal-side declaration as `metal_name`, `metal_type`, `metal_dims` (clspv drops
    unused arguments, so an ordinal may have no Vulkan slot).
  - `kernel.workgroup_size`: `[x, y, z]` when the module fixes it; when the size is spec-constant driven this is
    null and `workgroup_size_spec_constant_ids` holds the three spec ids to set at pipeline creation.
  - `toolchain`: the fingerprint that went into the cache key (see below).

A kernel name longer than 200 bytes (mlx instantiation names can be) truncates the file stem to the first 140 characters of
the name, a `-`, and 12 hex characters of the name's sha256; `name` in the JSON and the `--json` line always carry the full name.

Use the `spv` and `json` paths from a successful `--json` status object.
The reflection's `module` field currently keeps the full name even when the output stem is shortened.
Do not construct a filename from `name` or `module` for long names.

## Reflection schema

Top-level fields of `<stem>.json`:

| field | type | meaning |
| --- | --- | --- |
| `module` | string | the logical kernel name plus `.spv`; differs from the actual output filename for long names |
| `name` | string | the selected kernel's full logical name |
| `kernel` | object | the selected kernel; same object as `kernels[i]` |
| `kernels` | array | every kernel in the module; one compile produces exactly one |
| `capabilities` | string array | `OpCapability` names, e.g. `["Shader"]` |
| `extensions` | string array | `OpExtension` strings, e.g. `SPV_KHR_non_semantic_info` |
| `uses_cooperative_matrix` | bool | the `CooperativeMatrixKHR` capability is present |
| `workgroup_size_spec_constant_ids` | int[3] or null | the three spec ids for the x, y, z workgroup size when the size is spec-constant driven |
| `push_constant_regions` | object | clspv's own push-constant blocks, name to `{"offset", "size"}`; the pipeline's push-constant range must cover these plus every `pod_push_constant` argument |
| `toolchain` | object | the cache fingerprint: `clang`, `opt`, `clspv` version strings; `clspv_sha256`, `include_sha256`, `clspv_patches_sha256`, `pipeline_sha256` (the `sweep/*.py` passes), `sources_sha256` (64 hex each); `native_builtins` (`none` or `fma`) |

`kernel`:

| field | type | meaning |
| --- | --- | --- |
| `name` | string | the kernel name in the module |
| `workgroup_size` | int[3] or null | the fixed `[x, y, z]` when the module declares one; null means the spec-constant path above, which is what MSL input produces (Metal has no `reqd_work_group_size`) |
| `args` | array | the kernel's Vulkan arguments in kernel-argument order, `ordinal` ascending |

Each element of `kernel.args` (fields outside an argument's kind are absent):

| field | type | kinds | meaning |
| --- | --- | --- | --- |
| `ordinal` | int | all | position in the kernel's argument order |
| `kind` | string | all | `storage_buffer`, `uniform_buffer`, `pod_push_constant`, `pod_buffer`, `workgroup_memory` |
| `set`, `binding` | int | `storage_buffer`, `uniform_buffer`, `pod_buffer` | descriptor set and binding to bind the buffer at |
| `offset`, `size` | int | `pod_push_constant` (`pod_buffer` too) | byte range inside the push-constant block (or the POD buffer) |
| `spec_id`, `elem_size` | int | `workgroup_memory` | set the spec constant `spec_id` to the element count the host passes; elements are `elem_size` bytes |
| `metal_name`, `metal_type`, `metal_dims` | string | when the ordinal maps to a declared Metal argument | the Metal-side declaration; clspv drops unused arguments, so an ordinal can lack them |

## Worked example

Input, an mlx-style kernel with storage buffers, a by-value scalar and threadgroup scratch (the 32 sibling
kernels are all storage-buffer-only: TensorFold lowers Metal threadgroup declarations to in-body storage, so no
sibling exercises all three kinds and this minimal kernel stands in; every JSON line below is a real run):

```metal
template <typename T>
[[kernel]] void block_sum(device const T* values [[buffer(0)]],
                          device T* partials [[buffer(1)]],
                          const uint count,
                          threadgroup T* scratch,
                          uint gid [[thread_position_in_grid]],
                          uint lid [[thread_position_in_threadgroup]],
                          uint lsize [[threads_per_threadgroup]],
                          uint2 tgid [[threadgroup_position_in_grid]]) { ... }
template [[host_name("block_sum_f32")]] [[kernel]] decltype(block_sum<float>) block_sum<float>;
```

`m2v-compile --msl block_sum.metal --out DIR --json` exits 0 and writes `block_sum_f32.spv` and
`block_sum_f32.json`:

```json
{
 "module": "block_sum_f32.spv",
 "capabilities": ["Shader"],
 "extensions": ["SPV_KHR_non_semantic_info"],
 "uses_cooperative_matrix": false,
 "workgroup_size_spec_constant_ids": [0, 1, 2],
 "push_constant_regions": {
  "PushConstantRegionOffset": {"offset": 0, "size": 12},
  "PushConstantRegionGroupOffset": {"offset": 16, "size": 12}
 },
 "kernels": [ { "...": "the one entry shown under kernel" } ],
 "name": "block_sum_f32",
 "kernel": {
  "name": "block_sum_f32",
  "args": [
   {"ordinal": 0, "kind": "storage_buffer", "set": 0, "binding": 0,
    "metal_name": "values", "metal_type": "device const float*"},
   {"ordinal": 1, "kind": "storage_buffer", "set": 0, "binding": 1,
    "metal_name": "partials", "metal_type": "device float*"},
   {"ordinal": 2, "kind": "pod_push_constant", "offset": 32, "size": 4,
    "metal_name": "count", "metal_type": "const uint"}
  ],
  "workgroup_size": null
 },
 "module_sha256": "5b1e...0d",
 "source": {"file": "block_sum.metal", "sha256": "9c41...7a", "name": "", "native_builtins": "none", "defs": []},
 "toolchain": {"clang": "clang version 23.1.1 (...)", "opt": "LLVM (http://llvm.org/):",
  "clspv": "LLVM (http://llvm.org/):", "clspv_sha256": "00bc...65", "include_sha256": "465c...50",
  "clspv_patches_sha256": "9557...5e", "native_builtins": "none", "sources_sha256": "36e3...38",
  "clspv_markers": ["metal2vk:apply-implicit-casts-lossless-merge:v2", "..."]}
}
```

(the only elisions are the repeated `kernels` entry, the 64-hex hashes and the marker list), and how an omarchy-mlx style
dispatcher maps it:

- `values`, `partials`: descriptor set 0, bindings 0 and 1, `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER`.
- `count`: push constant, uint at byte 32. The push-constant block must also cover clspv's own regions
  (`PushConstantRegionOffset` at 0..12, `PushConstantRegionGroupOffset` at 16..28), so declare 36 bytes and write
  the region words the m2v host writes (zeros for a dispatch at offset 0, else the element offsets).
- workgroup size: `workgroup_size` is null, so set spec constants with ids 0, 1, 2 to the threadgroup x, y, z via
  `VkSpecializationInfo` at pipeline creation. A module with a fixed size reports it in `workgroup_size` instead.
- the `threadgroup T* scratch` parameter: lowered to a fixed module-scope Workgroup array (4096 elements of the
  element type in this build). Nothing to bind, no spec id, and no `workgroup_memory` argument appears: attr-style
  MSL kernels never produce one. `workgroup_memory` (set spec constant `spec_id` to the element count) comes only
  from the uzu DSL route today.
- grid and threadgroup counts: from the caller, as in Metal dispatch (ceil over the threadgroup dims).

`module_sha256` is the sha256 of the `.spv` written beside the JSON, `source` names the MSL file with its sha256 and
the `--name`, native-builtins recipe and `M2V_DEFS` it was compiled with, and `toolchain.clspv_markers` lists the
`metal2vk:<patch>:vN` markers found in the clspv binary (which patch versions it was built with). A host that receives
the pair without the cache can check that the module is the one this reflection describes, that it is not older than
the source file it names, and which clspv fixes produced it. These fields are written on a cache miss; a cached entry
written by an earlier m2v-compile, without them, is recompiled on first use rather than served.

## Status and exit codes

A non-ok result writes no new compiled artifacts to DIR and caches no failed compilation.
DIR can still exist and contain artifacts from an earlier successful invocation.
Check the exit status before using output files; file existence alone does not establish success.

| exit | stdout (no `--json`) | stderr | the integrator should |
| --- | --- | --- | --- |
| 0 | nothing | nothing | load `DIR/<name>.spv` and `DIR/<name>.json` |
| 2 | nothing | `error: <reason>` | fix the call; surface the line. Observed reasons, verbatim: `error: no such file: PATH`, `error: --timeout must be positive`, `error: CLANG=TOOL is not runnable; the toolchain is the sweep's (CLANG, OPT, CLSPV, SPIRV_VAL)` (likewise `OPT=`, `CLSPV=`, `SPIRV_VAL=`), `error: file does not hold exactly one entry; pass --name (N entries or instantiations)` (also what a template with no instantiation looks like without `--name`), and under `--name`: `error: no kernel entry named 'NAME'`, `error: name 'NAME' matches N entries or instantiations`, `error: template kernel without host_name instantiation` |
| 3 | `refused: CONSTRUCT in kernel NAME` | nothing | do not retry: the kernel needs a Metal 4 tensor-op lowering that does not exist (CONSTRUCT is `dextents`, `tensor<` or `mpp::`) |
| 4 | nothing | `error: FIRST-DIAGNOSTIC (log: PATH)` | surface the diagnostic and keep PATH: the full command log of the failed compile. A stage past `--timeout` has the shape `error: TOOL timed out after N s in kernel NAME (log: PATH)`. A wait on another process that holds the same cache key past `--timeout` prints `error: another m2v-compile holds key KEY past N s` with no log path |
| 5 | nothing | `error: FIRST-VALIDATOR-LINE (log: PATH)` | same; the module is invalid. The line literally begins `error: error: line ...`: the tool's prefix plus spirv-val's own |

With `--json`, stdout carries exactly one line: `status`, `cache` (`hit` or `miss`),
and for ok also `name`, `key` (the cache key, short), `spv`, `json` and `seconds`; for `refused` also `refused`
(the construct) and `kernel`; for errors `exit`, `seconds`, `detail` and, where one exists, `log`. `status` is a label:
`ok`, `refused`, `error` (exit 2, and exit 4 for a lock wait), `compile error` or `reflection failed` (exit 4), `spirv-val failed` (exit 5).
Branch on the exit code (0, 2, 3, 4, 5), not on the `status` text. The exit code is the machine contract; stderr is for humans.

## Calling it from C++

Use `fork`/`exec` or a subprocess library with separate argv entries.
Do not build a shell command from kernel names or paths.
The compiler uses per-stage timeouts.
The caller also needs an end-to-end deadline for startup, fingerprinting and pipe I/O.

1. Start the compiler in its own process group with `--json` and an explicit `--cache` directory.
2. Drain stdout and stderr concurrently.
   Use nonblocking I/O with `poll`/`select`, or a subprocess library that handles both pipes.
3. Enforce the deadline while reading, not only after EOF. On expiry, terminate the process group and reap the child.
4. Check the exit status before loading the returned `spv` and `json` paths; use the JSON `status` only as a label.
5. On failure, retain stderr and any reported `log` path. Do not reuse files left in the output directory.

Reading stdout to EOF before reading stderr can deadlock when the child's stderr pipe fills.
Blocking pipe reads before the deadline check also leave a wedged child outside the caller's timeout.
No C++ subprocess implementation is provided here.

The child inherits `CLANG`, `OPT`, `CLSPV`, `SPIRV_VAL`, `M2V_INCLUDE`, `M2V_OPT`, `M2V_DEFS` and `M2V_NATIVE_BUILTINS`; pass `--native-builtins` to make the choice independent of the environment.
Use an absolute `CLSPV` path as described above.
`M2V_CLSPV_TIMEOUT` is ignored: `--timeout` controls the pipeline stages.

## Cache

The key is `sha256` over: the MSL text, the requested `--name` (empty when absent), the toolchain fingerprint
(clang, opt and clspv versions, the clspv binary hash, sha256 of the `include/` tree, sha256 of `clspv-patches/`,
and one hash over every regular file below the MSL's own directory and below its parent).
The source-tree hash skips symlinks. It also skips the output and cache directories, but only when they are subdirectories below a hashed root (the MSL's directory or its parent). If `--out` or `--cache` is one of those two roots itself, its files are hashed, so the generated `.spv` and `.json` files change the next key. Keep the output and cache directories different from both roots.
The key also includes the include directory paths and compile flags (`M2V_OPT`, `M2V_DEFS`, and whether `M2V_NO_COHERENT` is set); the native-builtins choice is in the fingerprint, so `none` and `fma` never share an entry.

Layout under the cache directory:

```
keys/<key>/kernel.spv  kernel.json  meta.json   # one complete, atomically renamed entry per key
                                               # (plus the pipeline's src/, ll/, spv/ intermediates for debugging)
locks/<key>.lock                                   # per-key lock, one compiler at a time
logs/<key>.log                                     # full command log of a failed compile
tmp/<key-prefix>-<pid>/                            # staging, renamed into keys/ on success
```

A hit copies `kernel.spv` and `kernel.json` into DIR with no compiler run. A miss takes the per-key lock (waiting
up to `--timeout`), rechecks (the other process may have finished), compiles into a staging directory and lands
the entry with one `rename`, so two processes compiling the same key never corrupt the cache and a reader never
sees a partial entry. Changed toolchain, headers or source simply produce a new key; old entries stay until you
delete the cache directory. Two ceilings, by design: trees over 100k entries, 4096 files or 32 MiB of content are
hashed by count and newest mtime instead of content, and clocks that move file mtimes backwards invalidate
nothing (an edit that keeps every mtime on an oversized tree can go unnoticed).

The fingerprint does not follow header symlinks.
A compiler can read an external header through a symlink without hashing its contents.
Changing that target can therefore leave a stale cache hit.
Keep headers as regular files within the hashed roots, or use a fresh cache after external header changes.

## Workgroup atomic batching (opt-in)

`M2V_DEFS=-DM2V_BATCH_WORKGROUP_ATOMICS` merges unused, relaxed `uint` atomic
adds on an unaliased workgroup scalar in a straight-line phase bracketed by
workgroup AcquireRelease barriers. It preserves the modular sum and leaves
both barriers untouched. A read, used atomic result, alias, or non-relaxed
access prevents batching that accumulator.

## Subgroup atomic coalescing (opt-in)

`M2V_DEFS=-DM2V_SUBGROUP_ATOMIC_COALESCE` collapses relaxed, unused-result
32-bit integer atomics (`IAdd`, `SMin`, `UMin`, `SMax`, `UMax`, `And`, `Or`,
`Xor`) targeting a proven subgroup-uniform `Workgroup` or `StorageBuffer`
pointer into one `OpGroupNonUniform* Reduce` followed by an elected-lane
atomic (`OpGroupNonUniformElect`). It requires the module to already declare
`GroupNonUniform` and `GroupNonUniformArithmetic`, never adds capabilities,
refuses lane-dependent pointers, used results, and ordered atomics, and
preserves modular integer semantics under divergent control flow. See the
[matched Vulkan software receipt](../bench/subgroup-atomic-coalesce-lavapipe-abba.json).


See the [lavapipe ABBA receipt](../bench/workgroup-atomics-lavapipe-abba.json)
and `bench/workgroup_atomics_abba.py` for matched counts, parity, and timing
of a synthetic accumulator, not physical GPU or model throughput.

## Tests

`python3 tools/tests/run.py` from the repo root. It drives the CLI as a subprocess exactly as a host would, on
generated mlx-style kernels: a plain kernel, a template kernel with two `host_name` instantiations, a Metal 4
`tensor<` refusal and a syntax error. It checks the JSON shape, the exit codes, cache hit after miss, the
per-key lock under two concurrent invocations, that failures leave the output directory empty, and that every
produced module is byte-identical to what `sweep/m2v_sweep.py --dir` compiles for the same entry. It also covers
`--native-builtins` (separate cache entries, hits, recorded choice, rejection, precedence over the environment).
CI runs it in
the sweep job. With `M2V_SIBLING_ROOT` pointing at a TensorFold-layout checkout whose `zig/kernels/metal` holds
the 32 sibling kernels, it also runs the sibling parity block: 30 must compile, the `dextents` kernel must exit 3,
the invalid `wide_partial` module must exit 5, and every module must be byte-identical to the sweep's; it also
prints cold and warm medians for the 30.

### Run the hardware cases

The kernels in `cases/*.metal` need a GPU to run. CI only compiles them and drives `m2v-test.py` against a stand-in
runner (`check_hw_driver`). You need the toolchain from the README's Quick start, steps 0 to 2: clspv built with
`tools/apply-clspv-patches.sh` from this tree, `CLSPV`, `CLANG` and `OPT` exported, and `spirv-val` and `spirv-dis` on
`PATH`. Running also needs `python3` with `numpy` and a Vulkan 1.3 GPU. The `select_aggregate` case is only meaningful on
a clspv that carries the v2 lossless-merge guard; check yours first (no output means rebuild clspv from this tree):

```
strings "$CLSPV" | grep -o 'metal2vk:apply-implicit-casts-lossless-merge:v2' | head -1
```

**1. Compile** (any host with the toolchain, no GPU). From the repo root, into a clean directory; it stops at the first
failure:

```
(set -e; o=out/cases; rm -rf $o
python3 tools/m2v-compile --msl cases/packed_uint3_stride12.metal --out $o
for e in select_control select_scalar select_aggregate; do python3 tools/m2v-compile --msl cases/aggregate_select.metal --name $e --out $o; done
python3 tools/m2v-compile --msl cases/fma_boundaries.metal --name fma_software --out $o
python3 tools/m2v-compile --msl cases/fma_boundaries.metal --name fma_native --native-builtins fma --out $o
for e in waw_affine raw_lcg; do python3 tools/m2v-compile --msl cases/dispatch_attribution.metal --name $e --out $o; done)
```

**2. Send** to the GPU host in one step, only if it is a different machine (`GPUHOST` is yours). On a single machine, run
step 3 from the same directory:

```
rsync -a m2v-run.c m2v-test.py m2v_ref.py cases out GPUHOST:metal2vk/
```

**3. Build the runner, once** on the GPU host, and make the Khronos validation layer findable (or set `M2V_VALIDATION=0`
to run without it):

```
cd ~/metal2vk && cc -O2 m2v-run.c -lvulkan -o m2v-run    # add -I<Vulkan-Headers>/include if the headers are not installed
export VK_LAYER_PATH=<layer>/share/vulkan/explicit_layer.d LD_LIBRARY_PATH=<layer>/lib   # only for a layer outside the system paths
```

**4. Run**, one command per case, each into a new directory. Every case but `fma_general` should print only `PASS`
and exit 0. `fma_general` is a negative control: it exits 1 with `FAIL` by design, and the per-triple bits it records are
the result.

```
python3 m2v-test.py r-packed   ./m2v-run out/cases packed_uint3        # 12-byte triples read from byte offset 4
python3 m2v-test.py r-select   ./m2v-run out/cases aggregate_select    # select_aggregate fails on a clspv without the v2 guard
python3 m2v-test.py r-domain   ./m2v-run out/cases fma_domain          # both fma recipes exact on the finite-half domain
python3 m2v-test.py r-general  ./m2v-run out/cases fma_general         # expected FAIL: FP32 subnormals (see Math options)
python3 m2v-test.py r-empty    ./m2v-run out/cases empty_submit        # submit with no dispatch
python3 m2v-test.py r-warm     ./m2v-run out/cases warm_dispatch       # one dispatch after a warm-up submit
python3 m2v-test.py r-waw      ./m2v-run out/cases waw_repeat          # 32 dispatches writing the same output (WAW)
python3 m2v-test.py r-raw      ./m2v-run out/cases raw_chain           # 32 dispatches, each reading the last result (RAW)
python3 m2v-test.py r-controls ./m2v-run out/cases controls            # refusals: corrupt module, wrong reflection, ...
```

On a shared GPU host, prefix each command with that host's GPU lock (for example `flock /tmp/gpu.lock timeout 60`).
To choose a driver, set `VK_DRIVER_FILES` to its ICD file; `results.json` records which one loaded.

Each prints one line per result (`PASS`, `FAIL`, `ERROR`, `SKIP`, `TIMEOUT`, `LOST`, `INCOMPLETE`), with what differed
and the next step under a failure, then a summary naming the device and driver; exit 0 means every result passed.
`r-*/results.json` records the device, driver, float controls, loaded Vulkan libraries with their sha256, and per
result the typed status, the artifacts (module and reflection sha256, native-builtins recipe, clspv sha256 and patch
markers), the validation error count and one receipt per runner call (its arguments, deadline, status, required
features and times). A module whose sha256 differs from its reflection's `module_sha256`, a module compiled from a
`cases/` file that has since changed, a reflection without that identity, the wrong recipe, a reflection whose arguments differ from the case's, a software
Vulkan device and an `OUTDIR` that already holds files are all refused before any number is compared.

The four dispatch cases first run once with the validation layer and check the final buffer, then three times without
it and without timestamp queries, checking the buffer each time and reporting the median host wall time from
`vkQueueSubmit` to the fence wait returning; per-dispatch figures are that time amortized over the submit. The byte
figure counts what the kernel requests (4 bytes read and 4 written per element per dispatch, 1 Mi elements: 8 MiB),
not DRAM traffic: a working set this size can stay in the system cache. `empty_submit` submits a command buffer with
nothing recorded in it.
These are dispatch diagnostics, not model performance.

The failure paths run without hanging the GPU: `M2V_RUN_INJECT=device_lost` (or `timeout`) makes the runner report that
result after its real, completed fence wait; `M2V_RUN_INJECT=hang` makes it sleep on the CPU until `m2v-test.py`'s
deadline (fence limit plus 10 s) kills it. In each case the next device run in the same invocation is `INCOMPLETE`:

```
M2V_RUN_INJECT=device_lost python3 m2v-test.py r-lost ./m2v-run out/cases packed_uint3 aggregate_select   # LOST, then INCOMPLETE
M2V_RUN_INJECT=hang        python3 m2v-test.py r-hang ./m2v-run out/cases packed_uint3 aggregate_select   # TIMEOUT after 12 s, then INCOMPLETE
```

### Edit loop

The full block above is for first setup. The cache key hashes the whole `cases/` directory, so after any edit it
recompiles every module (about 4 s). While you iterate on one case, paste this once into a `bash` or `zsh` shell in the
repo root. It recompiles only that case's modules, sends them, and runs the case into a new directory under `out/` (git ignores it) named for the case, the time and the shell:

```
m2v_loop() {  # usage: m2v_loop CASE      (one of the case names in step 4, except controls)
  [ -n "$ZSH_VERSION" ] && setopt local_options sh_word_split   # zsh (the macOS default) does not split $n otherwise
  local c=$1 f= n= e o=out/cases r=${M2V_REMOTE:-metal2vk}
  case $c in
    packed_uint3|controls) f=packed_uint3_stride12 ;;
    aggregate_select) f=aggregate_select; n="select_control select_scalar select_aggregate" ;;
    fma_domain|fma_general) f=fma_boundaries; n="fma_software fma_native" ;;
    empty_submit|warm_dispatch|waw_repeat|raw_chain) f=dispatch_attribution; n="waw_affine raw_lcg" ;;
    *) echo "m2v_loop: unknown case '$c'" >&2; return 2 ;;
  esac
  mkdir -p $o || return
  if [ -z "$n" ]; then python3 tools/m2v-compile --msl cases/$f.metal --out $o || return; fi
  for e in $n; do
    if [ $e = fma_native ]; then python3 tools/m2v-compile --msl cases/$f.metal --name $e --native-builtins fma --out $o || return
    else python3 tools/m2v-compile --msl cases/$f.metal --name $e --out $o || return; fi
  done
  local d=out/r-$c-$(date +%Y%m%d-%H%M%S)-$$-$RANDOM run="${M2V_RUN_PREFIX:+$M2V_RUN_PREFIX }python3 m2v-test.py"
  if [ -z "$GPUHOST" ]; then $run $d ./m2v-run $o $c; return; fi
  rsync -aq -e "ssh $SSHOPT" m2v-run.c m2v-test.py m2v_ref.py cases out "$GPUHOST:$r/" || return
  ssh $SSHOPT "$GPUHOST" "cd $r && $run $d ./m2v-run $o $c"
}
```

Set what applies, once per shell: `GPUHOST` (leave unset to run on this machine), `M2V_REMOTE` (the directory on the GPU
host, relative to its home, default `metal2vk`), `SSHOPT` (extra `ssh` options, or empty), and `M2V_RUN_PREFIX` (for
example `flock /tmp/gpu.lock timeout 60`). The remote command runs in a fresh non-interactive shell that does not see
step 3's `export`, so put what the GPU host needs in the prefix with absolute paths, for example
`env VK_LAYER_PATH=<layer>/share/vulkan/explicit_layer.d LD_LIBRARY_PATH=<layer>/lib flock /tmp/gpu.lock timeout 60`;
without it the case reports `SKIP` (validation layer not found) and exits 3. The prefix may be left out only when the layer is in
a system path, or when you run without it (`env M2V_VALIDATION=0 ...`). A local run (no `GPUHOST`) needs `./m2v-run`
built first (step 3); without it the case ends `ERROR` with a bare `FileNotFoundError`. Do the first-setup steps once,
including building `m2v-run` on the GPU host. Then an edit
is the edit plus one command:

```
export GPUHOST=gpu-host SSHOPT=""
export M2V_RUN_PREFIX="env VK_LAYER_PATH=<layer>/share/vulkan/explicit_layer.d LD_LIBRARY_PATH=<layer>/lib flock /tmp/gpu.lock timeout 60"
$EDITOR cases/packed_uint3_stride12.metal && m2v_loop packed_uint3
```
