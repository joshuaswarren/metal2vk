# clspv-patches

Source-rewriting patches metal2vk applies to a pinned upstream clspv before building it. Each script edits
`google/clspv` at commit `f2b01dd6dce7058585eb4bcdb5326997cfeebfd4` (see `CLSPV_SHA` in `.github/workflows/sweep.yml`)
in place, is idempotent, and is driven by CI in the order listed below (`sweep.yml` runs every script against the
clspv tree before `ninja clspv`).

Upstream status column key:

- **m2v-specific** — encodes metal2vk's own protocol (builtin names, marker flag, spec-constant scheme); not
  upstreamable by design.
- **local fix** — a generic clspv bug fix written for this tree; correct for upstream clspv in principle, not
  submitted upstream, and re-verified only against the pinned commit.
- **local workaround** — makes our pipeline converge/survive rather than fixing the root cause the way upstream
  would want it fixed; not submitted.

## Apply order (CI)

| # | Script | Purpose | Upstream status |
|---|---|---|---|
| 1 | `apply-coopmat-lowering.py` | Adds the `m2v_mma_f32(float2,float2,float2)->float2` builtin, lowered to `OpCooperativeMatrixMulAddKHR` (8x8x8 f32, subgroup scope, Apple/Honeykrisp lane layout); also drops `llvm.trap` fall-off-the-end paths. | m2v-specific |
| 2 | `apply-coopmat-f16.py` | Adds `m2v_mma_f16` on top of the f32 lowering — half A/B operands into the same 8x8 coopmat path with f32 accumulate (the 8x8x8 f16/f16/f32 shape Honeykrisp advertises). Requires #1 first. | m2v-specific |
| 2a | `apply-coopmat-matmul2d.py` | Adds `m2v_matmul2d_f32` (and `_tg`): one memory-backed 16x16x16 f32 tile for `mpp::tensor_ops::matmul2d`. Requires #1 first. | m2v-specific |
| 2b | `apply-coopmat-epilogue.py` | Adds the `m2v_cm16_*` builtins: the f32 accumulator tile stays in a cooperative matrix through a bias and an activation. Requires 2a first. | m2v-specific |
| 2c | `apply-coopmat-bf16-tile.py` | Adds bfloat operands to the f32 tile (`m2v_cm16_mma_bf16`, and `_tg`) and `m2v_cm16_share`/`m2v_cm16_shared`, which hand a tile to the lanes through a Workgroup array. Requires 2b first. | m2v-specific |
| 2d | `apply-coopmat-int8.py` | Adds the `m2v_cm16i_*` builtins: 8-bit A and B into an i32 accumulator tile, with the signedness operands on the multiply. Requires 2b first. | m2v-specific |
| 3 | `apply-m2v-marker.py` | Adds a no-op `--m2v-spec-constants` cl option so the toolchain can prove the clspv binary carries the spec-constant patch (an unpatched clspv rejects the flag and the build falls back safely). | m2v-specific |
| 4 | `apply-spec-constants.py` | Teaches the producer the m2v function-constant protocol: `constant volatile <ty> __m2v_spec_<idx>` globals become `OpSpecConstant` (SpecId 1000+idx) and loads of them resolve to the spec value, so Vulkan pipeline specialization drives the dependent branches. | m2v-specific |
| 5 | `apply-undef-pointer-type.py` | Fixes `SPIRVProducerPass` OpPhi pointer-type mismatches: a per-SPIR-V-type `UndefValue` cache plus a `getSPIRVValue` re-route so VMap pointer-undef hits go through the constant producer with a TyHint. | local fix |
| 6 | `apply-simplify-ptr-bitcast-converge.py` | Makes `SimplifyPointerBitcastPass::runOnGEPFromGEP` converge: reports `Changed` from actual folds instead of worklist size, and skips pairs `GetIdxsForTyFromOffset` cannot represent (previously `llvm_unreachable` → UB in Release). | local fix |
| 7 | `apply-untyped-gep-predicate.py` | Makes the GEP producer path use `UntypedPointerStorageClass` (option-aware) instead of `Option::UntypedPointerAddressSpace` (address-space only), so `--untyped-pointers` OFF emits typed access chains like the OpVariable path. | local fix |
| 8 | `apply-untyped-capability-gate.py` | Gates `CapabilityUntypedPointersKHR`/`OpTypeUntypedPointerKHR` emission in `getSPIRVPointerType` on `--untyped-pointers`; without it the producer declared the capability while emitting only typed variables. | local fix |
| 9 | `apply-implicit-casts-converge.py` | Makes `runOnImplicitCasts` skip un-representable folds (the remaining half of the convergence fix started in #6), using the Ok out-param added by #6. | local fix |
| 10 | `apply-implicit-casts-hash-break.py` | Module-hash guard on `runOnImplicitCasts`: when a GEP pair flips between two shapes with no progress, the repeated hash clears `changed` so the pass converges. | local workaround |
| 11 | `apply-simplify-iteration-hash-break.py` | Iteration-granularity hash guard across all sub-passes of SimplifyPointerBitcast — catches two sub-passes together flipping a pair where per-sub-pass hashes never repeat. | local workaround |
| 12 | `apply-simplify-no-exit.py` | Replaces the pass's `exit(3)` non-convergence abort with a clean give-up, so a valid-IR module that misses the 200-iteration cap compiles on instead of killing the compiler. | local workaround |
| 13 | `apply-continue-latch.py` | Picks the loop latch itself as SPIR-V continue target when a unique latch exists (the upstream last-dominator scan mis-picks a nested loop's exit), and refreshes cached analyses around FixupStructuredCFGPass's CFG surgery. | local fix |
| 14 | `apply-producer-private-ptr-access-chain.py` | Handles the Function/Private storage class in the producer's GEP OpPtrAccessChain switch (previously `default: llvm_unreachable`, compiled out in Release = miscompile). | local fix |
| 15 | `apply-implicit-casts-lossless-merge.py` | Merges implicit-cast GEP pairs at the finer element granularity instead of divide-and-lose-remainder, so dynamic offsets stop decaying and re-folding each iteration. | local fix |
| 16 | `apply-isolate-continue-exits.py` | Widens `isolateContinue`: checks every exit block of an inner loop against the latch of every enclosing loop, not just the unique exit vs the immediate parent. | local fix |
| 17 | `apply-spb-converge.py` | Cross-block phi-base fold guard in runOnGEPFromGEP plus phi-incoming ownership rules, and `M2V-GIVEUP:` markers on every remaining give-up/skip path so non-converged states are loud and fatal. | local fix + m2v markers |
| 18 | `apply-structured-merge-continue.py` | Producer-level guarantee that a nested loop's merge block never doubles as an enclosing loop's continue target (the spirv-val loop-construct rejection). | local fix |
| 19 | `apply-bool-vector-bitcast.py` | Lowers bool-vector↔small-integer bitcasts (LoopVectorize's vectorized early-exit tests) to legal SPIR-V in the producer; bool vectors up to 64 lanes only. | local fix |
| 20 | `apply-ptr-convert-route.py` | Routes `ConvertValue` pointer conversions through the pointer-width integer — the last step of the opt-in 64-bit `M2V_PSB_CASES` physical-storage-buffer path for the four kimi/experts kernels. | local fix |
| 21 | `apply-pointer-type-fatal.py` | Turns `getSPIRVType`'s pointer-type `llvm_unreachable` (compiled out in Release, where the producer then loops forever printing `ptr addrspace(1)`) into a `report_fatal_error` naming the type. The sweep removes the common source, private arrays of buffer pointers, before clspv. | local fix |
| 22 | `apply-producer-ptr-select.py` | Lowers pointer-typed `select` on non-StorageBuffer pointers (SimplifyCFG's if-conversion of compare-and-pick diamonds into Workgroup scratch) by re-expanding each downstream load into the guarded diamond: one load per arm under the select's condition, phi join — the unselected arm is never dereferenced. The diamond merges at its join, and a load in a loop header or latch gets blocks of its own (`sweep/tests/ptr_select_loops.ll`). | local fix |
| 23 | `apply-relative-shuffle.py` | For the opt-in FP32 scalar and vector relative-shuffle shim, emits `OpGroupNonUniformShuffleUp` / `OpGroupNonUniformShuffleDown` with the delta operand, instead of computing and clamping an absolute lane index. Adds the relative subgroup capability only when used. | m2v-specific optimization |
| 24 | `apply-integer-subgroup-product.py` | Emits `OpGroupNonUniformIMul` for opt-in 32-bit integer subgroup reductions and prefix products, using the native reduce, inclusive scan and exclusive scan group operations. | m2v-specific optimization |

## Notes

- "Not submitted upstream" is literal: none of these exist in `google/clspv` at the pinned commit or were
  offered there; the pinned base is `f2b01dd6` and the patch series is re-applied from scratch on every CI build.
- `apply-spb-converge.py` is both kinds: the convergence guards are generic fixes, the `M2V-GIVEUP:` marker
  protocol is consumed by `sweep/m2v_sweep.py` and `compile.sh` (any marker line = failed module).
- The coopmat pair (#1, #2) must apply in order; every other script asserts the anchor text it edits, so a
  skipped dependency fails loudly rather than producing a half-patched tree.
