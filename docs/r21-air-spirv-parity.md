# AIR to SPIR-V parity for the mlx neural kernels

Date of this check: 2026-12-07.

The AIR column is the macOS metallib reference. The library is mlx 0.32.2, sha256 `dc59d1cceb1a5c7e578232e6e41e28e2c73c9463ac6dbc3886c3ee17ffc270ed`, captured 2026-11-29. Metal compiler: Apple metal version 32023.922. The instruction count is the capture tool's `air_instructions` field. A recount of indented non-comment lines in each saved AIR dump matches that field on every kernel that has a dump.

The SPIR-V column is the metal2vk lowering of the same kernel entry (clang-23, patched clspv). `spirv-val` below is a re-check of those saved modules with SPIRV-Tools v2026.3 on 2026-12-07. This host has no `clspv` binary, so the modules were not rebuilt today.

## Per-op table

| op | AIR instructions | parse | ir | spv | spirv-val now | gap |
|---|---:|---|---|---|---|---|
| rope_bfloat16 | 169 | ok | ok | ok | ok | |
| rope_freqs_bfloat16 | 167 | ok | ok | ok | ok | |
| rope_single_bfloat16 | 77 | ok | ok | ok | ok | |
| rope_large_bfloat16 | 161 | ok | ok | ok | ok | |
| rmsbfloat16 | 126 | ok | ok | ok | ok | |
| layer_normbfloat16 | 172 | ok | ok | ok | ok | |
| gemv_bfloat16_bm1_bn8_sm1_sn32_tm4_tn4 | 276 | ok | ok | ok | ok | |
| gemv_t_bfloat16_bm1_bn2_sm8_sn4_tm4_tn1 | 149 | ok | ok | ok | ok | |
| affine_qmv_bfloat16_t_gs_64_b_4_batch_1 | 694 | ok | ok | ok | ok | |
| affine_qmv_fast_bfloat16_t_gs_64_b_4_batch_0 | 174 | ok | ok | ok | ok | |
| sdpa_vector_2pass_1_gqa_bfloat16_t_64_64 | 294 | ok | ok | ok | ok | |
| sdpa_vector_bfloat16_t_64_64 | 305 | ok | ok | ok | ok | |
| v_copybfloat16bfloat16 | 6 | ok | ok | ok | ok | |
| affine_gather_qmm_n_bfloat16_t_gs_64_b_4 | 1754 | ok | ok | ok | ok | |
| contig_scan_inclusive_sum_int32_int32 | 149 | ok | ok | ok | ok | capture-time validator reported a missing Block decoration; SPIRV-Tools v2026.3 accepts the saved module |
| argmax_bfloat16 | 192 | ok | ok | FAIL | - | clspv gave up on a pointer rewrite |
| argmin_bfloat16 | 192 | ok | ok | FAIL | - | same pointer-rewrite give-up |
| steel_gather_mm_rhs_nax | 7169 | ok | ok | FAIL | - | clspv Invalid bitcast |
| sort_mbsort_float16_uint32_bn512_tn4 | 329 | FAIL | - | - | - | automatic variable in an invalid address space |
| implicit_gemm_conv_2d_general | 1033 | FAIL | - | - | - | int4 excess elements in a scalar initializer |
| steel_gemm_splitk_nn | none | ok | ok | ok | ok | no AIR dump in the 0.32.2 metallib capture |
| steel_attention_bfloat16 | 1876 on bq64_bk32 | FAIL | - | - | - | lowered entry is bq32_bk16; the metallib symbol is bq64_bk32, so the counts are not a pair |

## Tally

- 15 kernels: AIR dump present, lowering emitted SPIR-V, and `spirv-val` passes today.
- 1 kernel (`contig_scan`): SPIR-V exists and passes today's validator. The capture-time validator did not.
- 3 kernels: IR is fine, clspv refuses the module (`argmax`, `argmin`, `steel_gather_mm_rhs_nax`).
- 2 kernels: the front end refuses before IR (`sort`, `conv_2d`).
- 1 kernel (`steel_gemm_splitk`): SPIR-V passes, but the 0.32.2 metallib capture has no AIR dump.
- 1 kernel (`steel_attention`): the metallib symbol and the lowered entry are different tile configs, and the lowered entry fails to parse.

The pointer-rewrite give-up on the arg reductions is a clspv limit, not a missing shim. The sort, conv, and steel_attention parse failures are front-end gaps.
