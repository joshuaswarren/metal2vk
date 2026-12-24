# Coverage burn-down

Goal: every uzu and TensorFold Zig kernel produces valid Vulkan SPIR-V, then runs and matches a reference.

Measured with `sweep/m2v_sweep.py` on the typed-GEP route (clang 23, opt 23, clspv f2b01dd6 plus the cooperative matrix patch), 610 entry
points (uzu 121, TensorFold Zig 489). CI runs the same sweep on every PR and fails when an entry in `sweep/coverage-floor.txt` loses its valid
module; raise the floor with `sweep/check_coverage.py RESULT.json --update` in the PR that gains entries.

| when | valid SPIR-V | uzu | TensorFold | change |
|---|---|---|---|---|
| main's shim, sweep start | 232 of 609 (38.1%) | 70 | 162 | |
| shim additions (m2v_extra.h) | 316 of 609 (51.9%) | 75 | 241 | +84 |
| `m2v::mk` fix (clspv segfault on uzu gemm) | 323 of 609 (53.0%) | 82 | 241 | +7 |
| clang 23 toolchain, re-measured baseline | 325 of 609 (53.4%) | 84 | 241 | +2 |
| bfloat = `__bf16` + the bfloat_to_i16 pass | 382 of 609 (62.7%) | 90 | 292 | +57 |
| per-pointer-type UndefValue cache (clspv patch) | 417 of 609 (68.5%) | 92 | 325 | +35; all 37 OpPhi StorageBuffer entries become valid (the 32 row_projection + 4 nemotron_experts + 1 flashnext), 0 regressions, the 2 `bitcast of a non-numeric type` (glm/router) entries stay failing and move to a separate class |
| cov-frontend: host-preamble injection, CONSTRAINT-aware variants, simdgroup_load/store, vec conversions, `__generic` vector aliases (re-measured after the bfloat and ptr slices landed) | 401 of 609 (65.8%) | 102 | 299 | +19 over the 382 floor |
| cov-mpp: the MetalPerformancePrimitives shim (tensor views, `matmul2d` + cooperative tensors on the MLX/uzu/flashnext fragment layout, fp32 loops with subgroup shuffles), `mma_16x32` live behind M2V_NAX_MPP in the injected preamble, and the bfloat_to_i16 pass proving out on the flashnext modules (the clspv bfloat diagnostic loop is gone - those entries fail fast on class 3 now) | 441 of 609 (72.4%) | 102 | 339 | +40 over the 401 floor, no regressions |
| memcpy + ptr-array IR pre-passes (class 5 slice) | 446 of 609 (73.2%) | 102 | 344 | +45 over the 401 floor; all 12 `tf_qmv_wide` entries become valid (promote_ptr_arrays), the 3 `tf_gather_qmv` and 5 kimi/mla entries remain (pointer-as-runtime-data: needs a driver argument-model or clspv physical-pointer change); 2 new spirv-val loop-structure failures appeared in the uzu set |
| on main after the sib-shim + bfloat reconcile, re-measured with the ptr-slice clspv patches (undef cache, memcpy expansion, ptr-array promotion) | 486 of 609 (79.8%) | 102 | 384 | +45 over the 441 floor, no regressions; the 32 OpPhi and 12 qmv_wide entries hold; still failing: frag_get/frag_get_in overloads (38), spirv-val loop-structure (18), Invalid bitcast (15), 8-component TypeVector (11), timeouts (10), load_paired_vectors (6), ptr addrspace (4), non-convergence (3), bitcast non-numeric (2), plus a small tail |
| SimplifyPointerBitcast convergence family (capability gate, iteration + hash guards, no-exit) | 486 of 609 (79.8%) | 102 | 384 | count unchanged (no regressions), sweep wall clock 926 s -> 77 s, clspv aborts (exit 3) 3 -> 0 and timeouts 10 -> 0; the 10 former-timeout entries now fail fast on the untyped-pointers capability gap (needs the full untyped pipeline or a gated addCapability at getSPIRVPointerType's remaining site), the 3 tf_gather_qmv entries fail fast on an OpAccessChain type mismatch from the drifted fold (needs the pass's shape-flip root cause fixed); scripts: apply-untyped-capability-gate.py, apply-implicit-casts-hash-break.py, apply-simplify-iteration-hash-break.py, apply-simplify-no-exit.py |
| slice/cov-vec: deducible `vec<T, N>` alias in the shim (clang 20+ spells the ext_vector directly instead of `typename vec_sel<T, N>::type`) and clspv `--long-vector` (upstream LongVectorLoweringPass splits 8/16-component vectors for Vulkan) | 497 of 609 (81.6%) | 104 | 393 | +11 over the 486 floor, no regressions. The vec-deduction class closes: all 47 alias-blocked front-end overloads resolve (parse failures drop from 60 to 14). Disposition of the 47: 11 valid (6 affine_mm, glm_absorb_nax, glm_attn scores, fn_attn idx_scores, and ActivationTransform_v0/GatedActMul_v0 through store_hadamard_vector), 34 on the spirv-val loop-structure class, 1 on the injected qmm6 preamble's missing fp32 A/B mma_16x32 overload (tf_attn256_nax, unchanged), 1 progressed past load_paired_vectors onto uzu's select overload (Gemm_v1). Not alias-blocked and unchanged: the 4 attention row_reduce entries (clang deduces `__private AccumType` from the `thread Acc*` parameter vs plain `AccumType` from the scalar identity under the shim's empty `thread` macro) and the AccumulatorBlock 4-arg functional-cast clang limitation (1). The 8-component TypeVector class closes via --long-vector: all 11 land on loop-structure. 9 of the 15 Invalid-bitcast entries also clear it (6 kimi remain). The 10 clspv-timeout kimi/qwen entries now finish and name the real blocker: the producer emits OpUntypedAccessChainKHR without declaring the UntypedPointersKHR capability. spirv-val loop-structure (73) is now the largest class |
| slice/cov-vec rebased on the ptr+flatten main (7f066d6): measured with the CT's LLVM 23.1.1 (m2v-ct) and the merged clspv (486 patches + capability gate + convergence family), `--long-vector` on | 508 of 609 (83.4%) | 106 | 402 | +22 over the 486 floor, no regressions. The cov-vec fixes hold (11 shim/driver gains); main's capability gate closes the UntypedAccessChain class (10 kimi/qwen entries valid) and the convergence work unblocks unified_sampling (2, its `constant` initializer included); the 3 tf_gather_qmv entries rename to an OpAccessChain result-type mismatch (the drifted-fold root cause the convergence row names); spirv-val loop-structure stands at 74 - the next class |
| cov-loop: clspv patch (`clspv-patches/apply-continue-latch.py`), measured on the rebased tree (origin/main e01e895, incl. the cov-vec floor 508) with the CT clang 23.1.1 | 550 of 609 (90.3%) | 110 | 440 | +42 over the 508 floor, 0 lost. The spirv-val loop-structure class closes completely (74 -> 0): 16 nemotron/attn_partial + 2 ops/gemv wide + the stragglers only the structurized tree reaches (decode/fn_lane, glm_attn, glm_sparse_nax, nemotron_tree, ops/nax_gemm, prefill/fn_attn x2, uzu gdn/tree_verify out + tree_gram, matmul/gemm_trellis x2). Another 13 gains from the fail-fast classes the stale-LoopInfo CFG was also blocking (qmm6_nax 7, qmm6_nax_b 2, qmm_nax 3, kimi/dense_mma). Remaining: front-end overloads, Invalid bitcast, ptr addrspace, non-convergence, plus a small tail |
| cov-cap: producer private OpPtrAccessChain case + lossless implicit-cast merge (`apply-producer-private-ptr-access-chain.py`, `apply-implicit-casts-lossless-merge.py`), measured on the merged continue-latch tree with the CT clang 23.1.1 and a clean f2b01dd6 build of all 15 CI-order patches | 553 of 609 (90.8%) | 110 | 443 | +3 over the 550 floor, 0 lost; the last 4 target entries close: all 3 tf_gather_qmv and kimi k3_slice_mma (the continue-latch patch removed its loop-structure failure and the producer fix removed its untyped one); 12 of the 13 entries this slice started from were already valid in the 550 floor |
| cov-loop2: widened isolateContinue split (`apply-isolate-continue-exits.py`), measured on origin/main e3781ba with the CT clang 23.1.1 and a fresh build of all 16 CI-order patches | 585 of 609 (96.1%) | 111 | 474 | +32 over the 553 floor, 0 lost. The spirv-val loop-structure class closes for real (32 -> 0, see class 9): all 16 flashnext/lane_qmm_bytes_grouped, 4 prefill/attention_nax, 11 prefill/gemm_nax and uzu gdn/chunked/output_and_state v1 |
| spb-converge: SimplifyPointerBitcast cross-block phi fold + phi-incoming ownership, plus M2V-GIVEUP markers on every remaining give-up / skip path | 598 of 610 (98.0%) | 121 | 477 | 0 lost against the 598 floor, 0 regressions; the 8 nemotron rows kernels that an intermediate state of this slice regressed are valid again. Audit with a marker-instrumented build: 0 of the 598 valid entries pass through any give-up / skip path (the 200-iter cap, the two hash guards, the two un-representable-fold skips, and the new runOnPHIFromGEP representability guard); the 12 invalid entries fail on unrelated classes; the final sweep has zero M2V-GIVEUP lines anywhere. The drivers (sweep/m2v_sweep.py, compile.sh) treat any `M2V-GIVEUP:` line as a failure and keep no SPIR-V (extending the old "did not converge" check), and the earlier claim that the hash-break and skip paths were safe is corrected: they converge some modules on a cycle state that compiles, but nothing about a give-up state is provably correct, so every one is now loud and fatal. The cross-block phi-base fold guard (runOnGEPFromGEP skips a pair fold when the inner gep's base is a loop-carried phi and the pair straddles blocks) and the phi-incoming ownership rules in runOnUpgradeableConstantCasts / runOnImplicitCasts (a gep that feeds a pointer phi is runOnPHIFromGEP's to rewrite; the c[3]/c[5]/c[7] flip that appended one lshr or shl per convergence round is stopped) are in apply-spb-converge.py. Known open item, reassigned to the gate_up slice: the saved g7 gate_up reproducer (outside this repo's uzu/tf sweep universe) still shows the +256 ushort tail signature under M2V_ENFORCE_SPB_TAIL=1 with this binary - its residual flip is not converged here; the markers make it loud wherever it appears. Markers: spb-200iter, spb-iter-hash, implicit-casts-hash, gepfromgep-skip, implicit-casts-skip, phi-from-gep-skip. |
| cov-front2: the front-end/IR-stage family closes. Shim: `metal::select` accepts any vector condition (Metal's boolN; OpenCL's builtin needs matching element widths) and a `no_deduce` alias. Driver source passes: the identity parameter of a `thread T*` + `const T` pair stops deducing (the empty `thread` macro makes the array argument put the private address space inside T), vector-typed functional casts, alias constructors and `static_cast`-to-vector route through `m2v::mk` (Metal's elementwise float<->bfloat conversion), a program-scope `constant constexpr` class becomes an accessor function (a `__constant` lvalue cannot bind the copy constructor's reference), a const class lvalue in a conditional spells its copy, and the attribute run between a `template <...>` head and `kernel` no longer hides the template from the entry analysis (the nemotron file also yields its second instantiation, hence 610 rows). The injected `mma_16x32` deduces its element types like nax.h's (fp32 A/B for tf_attn256_nax). A clspv crash with no diagnostic retries the entry on the fully inlining front-end route, whose argument uses the descriptor pass can infer (uzu Gemm_v1's captured pointers). A generic-pointer IR retype was tried and thrown away: retyping `addrspace(4)` regressed 55 valid modules - clspv handles their generic memcpys as they are. Rebased on slice/cov-loop2 and re-measured with its widened isolateContinue build (all 16 CI-order patches) | 598 of 610 (98.0%) | 121 | 477 | +13 over the 585 floor, 0 lost; every front-end/IR failure of main is valid - row_reduce x4, the float<->bfloat construction x4, uzu select (Gemm_v1), nemotron sample x2, qmm6_nax_b's fp32 mma, and Gemv_v0's bfloat static_cast |
| cov-bit2: `apply-bool-vector-bitcast.py` (glm/router) and `sweep/hoist_struct_ptr_args.py` (kimi/mla and kda), rebased on main 7f75cad; a clspv built from f2b01dd6 plus all 19 workflow scripts, CT clang 23.1.1 | 606 of 610 (99.3%; 6 of them, the hoisted kimi mla/kda entries, are compile-valid only: the run stage needs one more storage buffer per hoisted member) | 121 | 485 | +8 over the 598 floor, 0 lost, zero M2V-GIVEUP lines. The 4 left are the kimi/experts runtime-pointer entries (class 8). Review fixes (w7K): the bool-vector lowering handles only bool vector (up to 64 lanes) to scalar integer, the dead and wrong reverse arm is removed; the hoist pass compared metadata names with ids so the shared `!kernel_arg_*` nodes got doubled entries, now deduplicated. Found while rebasing: the committed bool-vector script produced source that does not compile on a pristine chain (`CastInst&` and `Context`); fixed to `Instruction&` and `I.getContext()`, and the measured tree now equals pristine + the 19 scripts byte for byte. A third pass of this slice (`byte_uniform_geps.py`) moved no entry once the lossless merge landed and is not in this series |
| psb-experts (#66): `apply-ptr-convert-route.py` (clspv converts between a vector and a pointer through the pointer-width integer), plus the opt-in 64-bit mode `M2V_PSB_CASES` (clang `--target=spir64`, clspv `--arch=spir64 --physical-storage-buffers`, and the IR steps `memcpy_mixed_as.py --ptr-copies`, `psb_promote_ptr_arrays.py`, `psb_ptr_to_int.py`) for `k3_xp_up_r` and `k3_xp_down_r` | 610 of 610 (100.0%; 606 by default, the 4 kimi/experts entries only in the opt-in mode) | 121 | 489 | +4 over the 606 floor, 0 lost. A rebuild of the corpus with the new clspv and the mode off matched the sha256 of all 604 modules in the previous sweep output. This comparison was reported by the author of #66. CI does not upload modules, so no file holds it. The four modules pass `spirv-val --target-env vulkan1.3`. By the SPIR-V reflection, they take their pointer arguments as 8-byte addresses in the push-constant block, so a host must pass device addresses (`vkGetBufferDeviceAddress`). No GPU run of these four yet. |


A synthetic `pointer_array_reuse` case exercises a private pointer-array element address used by two loads. The original promotion declines that shape and the local clang 24 / patched clspv pipeline fails with `ptr addrspace(1)`; the updated promotion compiles it to validated SPIR-V. The pass handles inbounds GEPs with i32 indices only when the data layout explicitly gives a default pointer-index width of at least 32 bits; it declines unrecognized or escaped uses, unrecognized lifetime uses, quoted local or global names, and names or labels in its generated `%pa` namespace. CPU IR tests cover a store between two loads and refusal cases. This is compile and host-IR evidence; the case has not been checked on Vulkan hardware.


## Qwen4, GDN and fused kernels on TensorFold main

The sweep's TensorFold commit (`TF_SHA` in `.github/workflows/sweep.yml`, TensorFold 1.0.2) is older than the Qwen4 kernels, so no entry of
`sweep/coverage-floor.txt` is one of them. This is a separate measurement on TensorFold 59dd1fe8b: the files under `zig/kernels/metal` with
`qwen4`, `gdn` or `fuse` in their path, `zig/src/families/qwen4`, and the GDN files of `engines/mlx_tf/kernels`. That is 371 entry points in 66
files, compiled with `M2V_DEFS="-D__METAL_VERSION__=400 -DM2V_MPP_COOPMAT"`, clang 23.1.2, the patched clspv of main and SPIRV-Tools 2026.3.

| shim | valid SPIR-V |
|---|---|
| main db5816e | 151 of 371 (40.7%) |
| with the SIMD-group votes (`simd_any`, `simd_all`, `simd_ballot`, `simd_active_threads_mask`, `simd_is_first`, `simd_vote`) | 180 of 371 (48.5%) |
| with `tensor.slice<E0, E1>(x, y)`, the slice with static extents | 192 of 371 (51.8%) |
| with the sources joined as the host joins them (`sweep/host_join.py`) | 212 of 393 (53.9%) |
| main 6493408, which has the MLX elementwise work of #162 | 214 of 393 (54.5%) |
| main e77a867 (#166), where `signbit(v)` is ambiguous | 193 of 393 (49.1%) |
| main 95ad138 (#168) with `signbit` a template | 215 of 393 (54.7%) |
| with a struct copied out of `constant` memory (`sweep/constant_copy.py`) | 230 of 393 (58.5%) |
| with the bfloat and threadgroup forms below, and a pointer phi with a null left alone (`sweep/pointer_phi_to_index.py`) | 266 of 393 (67.7%) |
| with an overflow check through `mul_hi` and flat threadgroup vectors (`sweep/mul_overflow_check.py`, `sweep/threadgroup_vectors_to_scalars.py`) | 269 of 393 (68.4%) |

Three of these rows are other work passing through this set. #162 made two entries valid (`qwen3_5/fused.metal::qwen35_argmax` and
`qwen4/qsa_splitk_adapt.metal::qwen4_qsa_splitk_merge`: invalid at cd880ea, valid at b6c1f6e), and #168 one
(`qwen4/qsa_batch.metal::qwen4_attn_batch_p16`). #166 gave the shim a `metal::signbit` for float and half as plain functions. OpenCL has a
`signbit` of its own for both, so the unqualified `signbit(v)` that TensorFold's kernels write became ambiguous, and 21 entries of
`deepseek_v41/fused.metal` stopped compiling. The sweep's gate could not see it: no file of the pinned TensorFold commit calls `signbit`,
and 16 files of TensorFold main do. Across those 16 files 176 of 406 entries were valid at 95ad138, and 208 are with `signbit` a
template; all 32 that came back had failed on the ambiguous call. `tools/tests/test_signbit.py` compiles and runs both spellings.

`simd_any` was the first error of 40 entries: these kernels vote on a NaN or an out-of-range value before they take a quantized fast path. With
the votes in the shim (`include/m2v_extra.h`) 29 of the 40 are valid and no entry is lost. Each vote is its subgroup instruction
(`OpGroupNonUniformAny`, `All`, `Ballot`, `Elect`); clspv already lowered the OpenCL builtins, so there is no new patch.
`tools/tests/test_simd_vote.py` runs `cases/simd_vote.metal` on the CPU with one thread per lane and checks the instructions in the compiled module.

The static slice was the first error of 30 entries, the int8 and bfloat `matmul2d` kernels that walk K in blocks (`x.slice<64, 16>(k0, 0)`).
12 of them are valid with it and none is lost. A run-time K now comes from the slice's extents; `tools/tests/test_coopmat_bf16_tile.py` checks
that on tensors longer than the slices.

The host builds some libraries from several files (`@embedFile("bf16_proj.metal") ++ @embedFile("bf16_proj_fused.metal")`), and the sweep
compiled each file alone. 81 entries failed on a type, helper or macro that an earlier file of their library declares. The sweep now reads
the host's chains and compiles such a file from the joined text (see [sweep/README.md](../sweep/README.md)). On this set that is 128 entries
in 20 files:

- 20 of the 81 are valid, and no entry is lost.
- 58 now stop at an error of their own, which the table below counts.
- 3 still miss a declaration (`qwen4/moe_nvfp4.metal`): the host writes that header at run time, so no chain holds it.
- `qwen4/moe_exl3_nax_fused.metal` has 36 entries instead of 14. The other 22 are defined through a macro of `moe_exl3_nax.metal`, so they
  did not exist in the file alone. The set grows from 371 to 393 entries.

Of the 212 valid modules, 163 use subgroup instructions. 21 reach `matmul2d`. 6 of those multiply in cooperative matrices. 15 compute per lane:

- 9 multiply bfloat activations by `uint8_t` weights (`metal_nax_q8.metal`, `metal_nax_q8_dense.metal`). No shape in
  [coopmat-shapes.md](coopmat-shapes.md) has a floating-point A and an integer B, so these need the weights widened to bfloat first, which is
  exact for 8-bit values.
- 4 multiply `int8_t` by `int8_t` into an `int32_t` cooperative tensor (`qwen4/hc32_nax_i8.metal`, `q4i_mm64`). The 8-bit matrix path takes
  tensor destinations only, and none of the measured chips lists an 8-bit shape.
- 2 take cooperative tensors as sources (`qwen4_df_q6_nax_head_topk`, `qwen4_gdn_chunk_recur_nax`).

The three `simdgroup_matrix` kernels of `qwen3_5/fused.metal` multiply in cooperative matrices too.

`coherent(device)` on a buffer was the first error of 36 entries (`qwen4/moe_exl3_nax_fused.metal`). 5 more use it
(`moe_route_group_nax16.metal`) and failed on another error first. The shim and the sweep now read it (see "Device coherence" in [how-it-works.md](how-it-works.md)).
No entry becomes valid by that alone: all 41 stop at a later error, which the table counts. The 36 keep device addresses in a struct, the
largest class below. In the opt-in 64-bit mode (`M2V_PSB_CASES=qwen4_moe_exl3`) 34 of the 36 give valid SPIR-V, but a module of that mode
has no buffer variable to decorate, so it does not state the coherence the kernels rely on.

A struct copied out of `constant` memory was the first error of 21 entries: `Args a` by value, fed from `constant Args& args`
(`qwen4/q8_proj.metal`, `bf16_proj.metal`), and `const Slot s = slots[i];` with `constant Slot* slots` (`inkling2_exl3/dflash2_fuse_b.metal`).
The driver now wraps these copies in the shim's `m2v_constant_value()` (see "A struct copied out of `constant` memory" in
[how-it-works.md](how-it-works.md)). 15 of the 21 are valid. The other 6 stop at a later error, which the table counts: 4 at
`OpConvertUToPtr` and 2 at the pointer rewrite. No entry that was valid before stops being valid.
`tools/tests/test_constant_struct_copy.py` runs `cases/constant_struct_copy.metal` on the CPU against an exact reference and compiles it to a
module spirv-val accepts.

Seven spellings of the Qwen4 and Inkling kernels were the first error of 43 entries, all of them in clang:

| entries | the kernel writes | now |
|---|---|---|
| 12 | `threadgroup float part[(NSG - 1) * 8 * 32];` inside a block (`metal_nax_q8_dense.metal`). For 2 of them `NSG` is 1 and the array has no elements | the driver moves the declaration to the top of the kernel; it did not read a bound in parentheses. The empty array gets one element |
| 10 | `packed_ushort4` (`muse_glimmer/mg_dense_fused.metal`, `mg_exl3_fuse.metal`) | in the shim, aligned to its element |
| 9 | `frag<bfloat>(lo, hi)`, an alias template of `vec<T, 8>` built from two `bfloat4` (`inkling2_exl3/fp8_fused_nax.metal`) | the driver routes it through `m2v::mk` |
| 4 | `c ? *(const device bfloat4*)p : zero` (`qsa_flash_nax.metal`, `gdn_metal4_turbo.metal`, `gdn_chunk_nax.metal`) | `sweep/constant_copy.py` wraps the operands clang names |
| 4 | `0.0bf` (`inkling2_exl3/loop_prefill_fuse.metal`) | the driver writes the literal's bits |
| 3 | `frexp(a, ex)` with `int ex` (`drama3/gdn.metal`) | the shim's reference overloads of `frexp` and `modf` |
| 1 | `bfloat4(bfloat(0.0f))` (`qwen4/hc32_nax_i8.metal`) | a constructor of the shim's bfloat vectors |

See "bfloat as the Qwen4 and Inkling kernels write it" and "A threadgroup array declared inside a block" in
[how-it-works.md](how-it-works.md). 36 of the 43 are valid, and no entry that was valid before stops being valid. The other 7 stop at a
later error, which the table below counts: 4 at `OpConvertUToPtr`, 2 at an `OpAccessChain` that spirv-val refuses, and 1 at the pointer
rewrite.

3 of the 36 needed a second fix. `fp8_fused_nax.metal` picks a pointer or null (`ok ? p : nullptr`), which is a phi of a value and a
constant expression. `sweep/pointer_phi_to_index.py` read only the named incomings of a phi, took this one for a phi of one value and
replaced it by that value, and the module no longer verified: clspv refused 7 entries with `Instruction does not dominate all uses!`. The
pass now leaves a phi with an incoming it does not read; `sweep/tests/test_pointer_phi_incomings.py` checks it. Of the 7, 3 are valid
and 4 are the `OpConvertUToPtr` entries above.

The front end's output did not change for any entry that compiled before: the generated source and the LLVM IR handed to clspv are
byte for byte the same on main and on the branch for the 608 modules of the pinned corpus, for the 336 of this set that reached IR, and
for the 306 entries of the MLX floor. `tools/tests/test_bfloat_forms.py` and `tools/tests/test_threadgroup_block.py` run
`cases/bfloat_forms.metal` and `cases/threadgroup_block.metal` on the CPU against exact references and compile them to modules
spirv-val accepts.

Three more entries are valid with two rewrites of the IR: `q4_sf_plan` (`qwen4/safetensors_moe.metal`), which checks
`ulong(a) * b > 0xFFFFFFFF`, and `tf_inkling2_loop_gates_zeta_r4` and `_otf` (`inkling2_exl3/loop_prefill_fuse.metal`), which address a
`threadgroup bfloat4` array by element. `extents<int, 128, 64>`, extents written in the type, is in the shim. No entry becomes valid by
that: the 4 of `qwen4/int8_exl3_prefill.metal` stop at a later error, which the table counts.

The other 124 entries of the last row, by first error:

| entries | first error | where the fix is |
|---|---|---|
| 76 | spirv-val: `OpConvertUToPtr` without its capability, in 13 files (`qwen4/moe_exl3_nax_fused.metal`, `moe_exl3_nax.metal`, `moe_exl3.metal` and ten more). These kernels keep buffer pointers or device addresses in a struct. Until #168 most of them stopped in clspv, at the private struct of pointers | not tried on the set: the opt-in 64-bit mode has the capability |
| 20 | clspv gives up on a pointer rewrite (`qwen4/safetensors_moe.metal`, `safetensors_moe_fp8.metal`, `inkling2_exl3/dflash2_fuse_b.metal`, `qwen4/qsa_flash_nax.metal`, the tfq6 files of `zig/src/families/qwen4`) | clspv |
| 7 | spirv-val: the result type of an `OpPtrAccessChain` does not match (the tfq6 files of `zig/src/families/qwen4`) | clspv |
| 2 | a 32x32 product over 4 SIMD-groups, 8 rows for each: the shim's tiles have 16 or 32 rows (`gdn_chunk_wy`, in `qwen4/gdn_chunk_nax.metal` and `engines/mlx_tf/kernels/gdn_chunk_nax.metal`). The driver reports these as refused, since the diagnostic names a Metal 4 tensor type | shim (`MetalPerformancePrimitives.h`) |
| 5 | a `threadgroup` variable with an initializer, declared in the kernel body (`moe_route_group_nax16.metal`). Whether Metal stores the value once for the threadgroup or in every thread that passes is not settled | a Metal run that tells the two apart, then a driver source pass |
| 6 | clspv: no SPIR-V type for a private array or struct of pointers (`qwen4/moe_exl3_nax_fused.metal`, `int8_exl3_prefill.metal`) | IR pre-pass or clspv |
| 4 | spirv-val: loop header with more than one back edge | clspv |
| 3 | a header the host writes at run time (`qwen4/moe_nvfp4.metal`) | not in the sources |
| 1 | clspv: a GEP whose address space does not match its type (`qwen4/loop4hc.metal`) | clspv |

## Failure classes

Counted by the entry's first error. The per-entry messages are in `sweep/results/FAILURES.md`, the ranked families in
`sweep/results/FEATURES.md`.

| # | class | entries | fix route | owner | status |
|---|---|---|---|---|---|
| 1 | Metal 4 tensor ops (`mpp::tensor_ops`, `tensor`, `dextents`, `execution_simdgroups`, cooperative tensors) | 0 (closed) | done for the constructs: the shim (`include/MetalPerformancePrimitives/MetalPerformancePrimitives.h`) implements every construct the entries reach (see the construct table below) and the whole mpp slice went valid with it plus the cov-vec fixes: the deducible `vec<T, N>` alias resolved the frag-family/`mma_16x32`/`ThreadVector` template deduction, and clspv `--long-vector` clears the 8-component fragments those kernels materialize | mpp slice | closed (cov-vec) |
| 2 | clspv does not finish (90 s limit; still no result at 400 s for the seven checked) | 0 | closed twice over: the convergence family (main) stopped the hangs and the capability gate (main) named their real blocker, which is now fixed - under the integrated measurement nothing times out and no entry fails on the capability gap | sweep slice | closed |
| 3 | clspv pointer passes (`OpPhi` of a `[4 x i8]` pointer and a typed pointer: 37, `Invalid bitcast`: 2, bitcast of a non-numeric type: 2) | 0 (37 fixed) | clspv patch: per-SPIR-V-type UndefValue cache in `SPIRVProducerPass` (`clspv-patches/apply-undef-pointer-type.py`) plus a `getSPIRVValue` re-route so VMap-hits on a pointer undef go through the constant producer when the caller has a TyHint. All 37 OpPhi entries become valid (32 row_projection + 4 nemotron_experts + 1 flashnext). The 2 `Invalid bitcast` (kimi) and 2 `bitcast of a non-numeric type` (glm/router) are separate root causes and become class 8 | sweep slice | closed (37 / 37); the 4 bitcast cases move to class 8 |
| 4 | `c ? bfloat : float` is ambiguous (bfloat converts both ways) | 0 | closed on clang 23: `bfloat` is `__bf16` (a real arithmetic type, so Metal's rule - a conditional of bfloat and float is float - holds in C++), with `sweep/bfloat_to_i16.py` retyping the LLVM bfloat to i16 for clspv; the clang 19 struct fallback keeps the class open there | sweep slice | closed |
| 5 | clspv, other (`ptr addrspace(N)` operand: the 4 kimi/mla entries; `llvm.memcpy` with mixed address spaces fixed earlier by `sweep/memcpy_mixed_as.py`) | 0 | closed by `sweep/hoist_struct_ptr_args.py`: pointer members of kernel argument structs that the kernel LOADS are hoisted to their own buffer arguments, dead ones are retyped to integers (offsets and the host byte layout unchanged); the run stage needs one extra storage buffer per hoisted member in `m2v_sweep_run.py` (not done) | sweep slice | closed |
| 6 | small front-end gaps (`template:frag`, clang frontend failures, the two `static_assert`s, `Mark`, `excess elements`) | 15 | shim header, constraint-aware variant picks | sweep slice | mostly closed: the `static_assert` tiles now honor uzu CONSTRAINT (gemv v0/v1 and qmm6 `tf_parts_sum` valid; on the `__bf16` shim the gemv pair moves to a bfloat-vector to float4 `static_cast`, the bfloat slice's type), the `template:frag` and qmm6 `tfq6` helpers come from the injected host preamble (the rest of qmm6_nax_b lands on the clspv timeout), `excess elements` reduced to the 4-arg vector functional cast through a typedef (`AccumulatorBlock(a, b, c, d)`, a clang OpenCL C++ limitation); `Mark` closed on cov-front2 (the program-scope `constant` struct becomes an accessor function, and the conditional operands spell their lvalue-to-rvalue conversion). store_hadamard_vector, the bfloat `+=` and the constant-address-space initializer moved to fix/uzu-shim-easy |
| 7 | symbols the host provides (`quad_dot`, `sq_acc`, `fsoftplus`, `simd_topk_all`, `fz_tile`, `simdgroup_load`, `simdgroup_store` on a layout the shim lacks) | 6 | shim header, or a stand-in value in the driver | sweep slice | closed: the driver injects the TensorFold host preambles on demand (nax.h frag family, flashnext elementwise/topk, kda_rows quad_dot/sq_acc/mlx_sigmoid_precise, identity fz_tile), the shim gained simdgroup_load/simdgroup_store (Apple 8x8 layout); every entry is valid or on another class's named error |
| 8 | clspv bitcast (`bitcast <4 x i8> to ptr addrspace(1)`: the 4 kimi/experts entries `k3_xp_up_r1`, `k3_xp_up_r4`, `k3_xp_down_r1`, `k3_xp_down_r4`) | 0 (4 fixed in the opt-in mode) | the 2 glm/router entries (`OpBitcast %uchar` from a bool vector: LoopVectorize writes the early-exit test of a vectorized loop as `bitcast <4 x i1> to i4`) are closed by `clspv-patches/apply-bool-vector-bitcast.py` (pack lowering in the producer: bool vector to scalar integer); kimi/kda and mla_attend closed by the struct-pointer hoist. The 4 kimi/experts entries read `ExpertPtrs`, a runtime-indexed table of GPU addresses. That needs physical storage buffer pointers, so a 64-bit module. They are closed by `clspv-patches/apply-ptr-convert-route.py` and the opt-in 64-bit mode `M2V_PSB_CASES` (#66). The default 32-bit pipeline is unchanged | sweep slice | closed in the opt-in mode: valid SPIR-V, no GPU run yet |
| 9 | spirv-val loop structure (`Header block is contained in the loop construct headed by X, but its merge block is not`: clspv's structurizer output fails Vulkan's structured-CFG rules) | 0 | closed by `clspv-patches/apply-continue-latch.py` plus `clspv-patches/apply-isolate-continue-exits.py` (cov-loop2). Root cause: the failing shape is a nested loop whose unique exit block IS the enclosing loop's latch (one LLVM block, both the inner loop's `getExitBlock()` and the outer loop's latch), so the inner loop's merge block doubles as the outer loop's continue target; and the merge-separating split that `FixupStructuredCFGPass::isolateContinue` exists to insert never happened, because the pass's three CFG-rewriting helpers share one cached LoopInfo that predates StructurizeCFG's rewrite while the pass claims every analysis preserved - `loop->contains()` found no predecessors and the split silently no-op'd, and `isolateConvergentLatch`'s latch surgery could re-create the collision afterwards. The patch prefers `getLoopLatch()` as the continue target in `PopulateStructuredCFGMaps` and `ComputeStructuredOrder` (the latch dominates itself, satisfying the spec's continue-target rule; the dominator scan remains as the no-unique-latch fallback) and invalidates the function analyses around every helper plus once more on the settled CFG so the split runs on the post-StructurizeCFG CFG and the producer recomputes on the final CFG. Side effect: 10 former-timeout entries (qwen3_5 qmm, kimi dense_mma/synth, prefill/qmm_nax) now finish and validate - the stale-LoopInfo CFG was also what the pointer passes choked on | cov-loop + cov-loop2 slices | closed (was 74 on the 508 floor; the continue-latch fix alone measured 0 on the cov-loop binary but left 32 entries failing on a clean build of the full CI patch chain - the cov-loop2 row re-opens and re-closes the class) |
| 10 | clspv SPIR-V producer emits `OpUntypedAccessChainKHR` without declaring the `UntypedPointersKHR` capability (10 kimi/qwen qmm entries; previously clspv-timeouts on the same IR) | 0 (10 fixed) | closed on main (capability gate); all 10 entries are valid under the integrated measurement | sweep slice | closed |


Class 1 construct table (entries whose sources reach each construct, over all 609; class 1 blocked first on 98 entries at the c23 sweep, 40 after the shim):

| construct | entries | status |
|---|---|---|
| `tensor<T, dextents<int32_t, 2>, tensor_inline>` views over device/threadgroup memory, `slice`, strides | 77 | shim: implemented |
| `uint4b_format` elements (two per byte) | 36 | shim: implemented |
| `matmul2d_descriptor` (transposes, relaxed flag, multiply / multiply_accumulate) + `matmul2d<desc, scope>` (descriptor as integer NTTP via constexpr conversion; class-type NTTPs need C++20) | 77 | shim: implemented |
| `run(tensor, tensor, coop)` and mixed tensor/cooperative operands, fp32 accumulate | 77 | shim: implemented |
| `get_destination_cooperative_tensor` + per-element `operator[]` | 77 | shim: implemented |
| `execution_simdgroup` scope | 41 | shim: implemented |
| `execution_simdgroups<2>` scope (column bands; 32-row tiles row-banded, incl. one 32-lane group covering a 32-row tile) | 36 | shim: implemented |
| `get_multidimensional_index` (ids[0] = column, ids[1] = row) | 36 | shim: implemented; tools/tests/test_multidimensional_index.py checks it against `run` on every tile shape |
| `run` with an `int32_t` destination (`int8 x int8`, `uint8 x uint8`, `uint8 x uint4b`), exact 32-bit accumulate | not counted | shim: implemented; opt-in cooperative-matrix tiles, see [coopmat-shapes.md](coopmat-shapes.md) |
| `get_left/right_input_cooperative_tensor`, the left one also initialized from another op's tensor | 16 | shim: implemented |
| `metal::remove_addrspace_t` | 48 | metal_stdlib: implemented |
| nax.h frag family + `mma_16x32` | 48 | closed on cov-vec: the deducible `vec<T, N>` alias lets every nax.h template (frag_get/frag_get_in/frag_put, `mma_16x32`) deduce its element type from the source, so the entries compile from their own nax.h; of the 47 entries the alias had blocked, 11 are valid, 34 continue on the spirv-val loop-structure class, and 2 carry named deeper errors (qmm6 preamble mma overload, uzu select); the injected qmm6 preamble stays only for the files that carry no nax.h (qmm6_nax_b) |

The fragment layout the shim implements (MLX steel NAX, uzu `MxuFragmentOps<true>`, flashnext and nemotron all pack for it; verified bijective against all four call sites): lane l of a 32-lane group holds x = (l & 8) + 4 * (l & 1), y = 4 * ((l >> 4) & 1) + ((l >> 1) & 3); element i of a 16-row tile is at row y + 8 * ((i >> 2) & 1), column x + (i & 3) + 16 * (i >> 3); with `execution_simdgroups<N>` the 32-lane groups tile columns, or rows for 32-row tiles. uzu's `MxuStrictFragmentOps` packs for the other (strict) hardware layout; under the emulation its mma results land permuted - valid modules, Apple-relative numerics differ.

The clspv bfloat diagnostic loop this slice reported (class 2): the modules reached clspv with the LLVM bfloat type still in them and clspv looped printing `Err: SrcTy = bfloat - DstTy = i16 - CstVal = 16` (~1.4M lines in 120 s). The bfloat_to_i16 pass clears it - after the pass no bfloat type remains (only mangled names and metadata strings) and those entries fail fast on class 3's `Invalid bitcast` instead of timing out; the pass is not missing a construct for these modules.

Untyped-pointers capability on the qmm family (closed this slice): the producer's GEP case classifies any GEP with a non-zero first index as OpPtrAccessChain and switches on the storage class; the switch has no Function/Private case, so the simdgroup accumulator tiles (vector GEPs with a non-zero first index on private memory) reached `default: llvm_unreachable`, which Release builds compile out. The miscompiled fall-through executed the untyped needs_array path with --untyped-pointers OFF (verified at runtime: `Option::UntypedPointers()` returns false for these compiles) and declared `OpCapability UntypedPointersKHR` plus `OpUntypedAccessChainKHR` on otherwise typed modules - which is why gating the two predicate sites on the option (apply-untyped-gep-predicate, apply-untyped-capability-gate) changed nothing. `apply-producer-private-ptr-access-chain.py` adds the Function/Private case (legal typed OpPtrAccessChain; the existing !untyped path already requests VariablePointers). A build race hid the earlier gate: the shipped covptr binary's SPIRVProducerPass.cpp.o finished 37 s after the gate edit landed, so that binary never contained the gate; every measurement above comes from a clean rebuild of the patched source.

tf_gather_qmv OpAccessChain type mismatch (closed this slice): runOnImplicitCasts folded pairs like `gep i8, (gep i32 base, %a), %b` by regenerating indices at the inner element's granularity, and `GetIdxsForTyFromOffset`'s dynamic path divides (%b / 4), dropping the sub-word remainder; the reverse conversion multiplies back, so the same pair re-folded every outer-loop iteration, appending one lshr/shl link per pass (the module diff between invocations shows a chain of ~100 alternating `lshr i32 %x, 2` / `shl i32 %x, 2` nodes where the source had one byte index) and decaying the offset, which the iteration-hash guards cannot catch because the module genuinely changes each round. `apply-implicit-casts-lossless-merge.py` merges such pairs at the finer of the two granularities - both offsets scale UP to that unit, a multiply, which is lossless - leaving the byte-granular chain that ReplacePointerBitcastPass lowers into typed word loads; aggregate and unsized types keep the old path.

spirv-val loop structure, reopened and closed by cov-loop2: the closure row above was not stable across clspv binaries - the cov-loop measurement reported 0, while the committed post-cov-cap sweep results (a clean f2b01dd6 build of the 15-patch CI chain) list 32 entries failing on exactly this message (16 flashnext/lane_qmm_bytes_grouped, 4 prefill/attention_nax, 11 prefill/gemm_nax, uzu gdn/chunked/output_and_state v1). The shape is a refinement of the one continue-latch fixed: after StructurizeCFG, the inner loop's merge block is again the enclosing loop's latch (the SPIR-V continue target), but this time the inner loop reaches that latch through a grandparent loop (not the immediate parent) or through one of several exit edges, so the old isolateContinue check - unique exit vs immediate parent's latch - never fired; on the gdn input IR no such block pair exists at all, StructurizeCFG's flow blocks create it. The validator rejects the module because the loop construct of the enclosing loop excludes blocks dominated by its continue target, so the inner merge lands in the continue construct instead of the construct (SPIRV-Tools Construct::blocks: a loop construct excludes blocks dominated by the continue target). `apply-isolate-continue-exits.py` widens the same split to every exit block of the inner loop against the latch of every enclosing loop: inner-loop edges into the shared block are redirected through a fresh fall-through block that becomes the inner merge inside the enclosing construct, and the old block keeps the latch role and the continue target. Not covered: loops without a unique latch, where the producer's continue scan picks the last non-header block that this pass cannot predict (no current entry lands there). Measured on the 16-patch chain: the class goes 32 -> 0 with no other entry changing state.

Order of work: 4, 6 and 7 first (shim only, one commit each), then 3 and 5 (one IR pre-pass), then 2, with 1 following the coopmat slice.

The coverage number is posted after each class lands.

## Rules for this file

- A row closes when the sweep shows its entries valid, not when a fix is written.
- A class that splits gets a new row; counts are re-taken from the last sweep, so rows can change when an earlier class lands.
- A fix that makes SPIR-V valid but wrong is a regression; the run stage (`sweep/m2v_sweep_run.py`) is where those show.

## Test-driver failures

Unknown cases must exit 2 before dispatch; runner errors or failed comparisons must exit 1. `tools/tests/test_driver_exit.py` exercises the actual script in child processes without opening a GPU. Compile coverage is unchanged.

## Explicit native-FMA selection

The opt-in compiler recipe is included in cache/reflection identity. The retained default-recipe comparison produced byte-identical SPIR-V for 540/540 sweep modules; this adds no compile-coverage claim. `tools/tests/run.py` checks option precedence, invalid values and cache separation. Native arithmetic must be qualified for each operand domain and device.
## Lossless-merge offset correctness

The aggregate-selection fixture produces valid but numerically wrong SPIR-V with the old merge patch. The corrected compiler preserves `(g << 4) | k` byte offsets instead of doubling the element contribution to `(g << 5) | k`. `sweep/tests/run.py` checks all four offsets in `lossless_merge_guard.ll`. A retained 540-module comparison found 535 byte-identical modules and five changed candidates; those five were not run on hardware. An external hardware harness reported the standalone selection fixture passing on Apple M1 / Honeykrisp Mesa 26.2.5 with validation enabled. That harness, its captures, and the 540-module comparison captures are retained outside this repository and are not reproducible from its contents. These are historical external observations; the included automated check is the structural regression. This is a correctness fix, not a compile-coverage increase.
## Packed three-word storage

`cases/packed_uint3_stride12.metal` compiles and validates with 12-byte size and 4-byte alignment. The included kernel reads two adjacent triples starting at byte offset 4 and writes six words plus size/alignment. An external hardware harness reported all eight uint32 outputs matching on Apple M1 / Honeykrisp Mesa 26.2.5 with validation enabled. That harness and its captures are retained outside this repository, so the hardware result is not reproducible from this repository alone; the included automated checks compile and inspect the kernel. The base shim rejects the missing type. Storage and indexing only; packed-vector arithmetic is outside this change. No full-corpus coverage count is claimed.

## 1-bit Hadamard scan

`cases/h1_scan.metal` is the shortlist stage of a two-stage output head: rows and queries are reduced to the signs of their Hadamard transforms, and a row's score is `dims - 2 * popcount(row ^ query)`. The kernel was written for this corpus from that description. It needed `metal::popcount`, which the shim lacked (only the unqualified name compiled). tools/tests/test_h1_scan.py runs it on the CPU against sign inner products from 32 to 2048 dimensions and a Hadamard shortlist, and compiles it through `tools/m2v-compile` to a `spirv-val` clean module. No device run is claimed.

## Scalar precise-rsqrt compatibility

The public 8,391-input fixture compares native-Metal output separately from its exact-rational mathematical oracle. On the recorded M1/Honeykrisp tuple, the old shim has 1,346 finite mismatches and the scoped correction has zero; the half-propagation fixture changes from 29 mismatches to zero. Native-FMA compilation of the correction is explicitly unsupported. See [the contract and commands](precise-rsqrt.md). This is numerical compatibility evidence, not a new whole-corpus compile-coverage count.


## Filled SIMD-group matrices

`tools/tests/run.py` compiles and validates the three-template-parameter Metal spelling for an 8x8 filled matrix, as well as the existing two-parameter shim spelling. The test exercises both fragment elements but does not run on a GPU or establish their values on a device. The shim's added overload is limited to its existing 8x8 fragment layout; no full-corpus coverage count is claimed.
