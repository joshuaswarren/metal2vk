# air2spv per-op parity audit: the pinned MLX custom-kernel inventory

Row ask: audit the AIR-to-SPIR-V lowering for the mlx neural kernels against
macOS metallib reference outputs, as a per-op parity table. This audit walks
the recorded measurements, verifies what is verifiable offline, and names the
exact state of the two legs that cannot run today.

## 1. The lowering side (recorded run, verified intact)

`sweep/mlx-batch/` holds the statically assembled MSL for the pinned MLX
custom-kernel inventory (107 AST `metal_kernel()` callsites across
mlx-lm@2184db2, mlx-vlm, mlx-examples and mlx-audio; 119 assembled variants;
105 callsites covered, 2 not assembled). The combined results table is the
per-op lowering record:

| family | kernels | compile | spirv-val |
|---|---:|---:|---:|
| top | 14 | 14 | 14 |
| vlmA | 29 | 29 | 29 |
| vlmb | 60 | 60 | 60 |
| others | 16 | 16 | 16 |
| **total** | **119** | **119** | **119** |

Every row carries the upstream callsite and a distinct source sha256; the
batch is compile-plus-validation only (spirv-val Vulkan 1.3) - no GPU
dispatch was performed for this set. The batch summary's one unresolved
note (`quantized_verify_nvfp4_argmax_t2_k64_n64_fp16`) does not appear as a
failed row in `results-all.tsv`; treat it as a variant-level caveat, not a
table failure.

## 2. The runtime-reference side

Runtime parity for this lowering exists for the sibling corpus only: the
32-kernel TensorFold/uzu set ran on an M1 and agreed with the reference
31 of 31 (5 of about 9,200 values differing inside the source's own slack;
one kernel needs the M5 chip's tensor ops and is refused). For the 119 mlx
kernels above, runtime dispatch and any metallib comparison have NOT been
run.

## 3. macOS metallib references: what is verifiable today

The reference output of macOS's own lowering (Metal's JIT .metallib) lives
on macOS hosts. The fleet's macOS host is lease-locked for production work,
the official mlx macOS wheel ships no metallib (kernels JIT-compile at
runtime; the wheel's dylib carries no MTLB blob - checked), and the pinned
air2spv toolchain (clspv f2b01dd6 + clang-24/opt-24) plus its compile cache
were lost in the studio disk reclaim: the build log on this host shows the
pinned build completed (3813 targets, 2026-11-29) and the build directory is
gone. A fresh metallib-vs-SPIR-V compare therefore cannot run today.

## 4. Per-op verdict

| leg | state |
|---|---|
| compile parity (119 mlx callsite variants) | 119/119 valid, recorded and re-verified from the results table |
| validation parity (spirv-val, Vulkan 1.3) | 119/119 clean, same record |
| runtime parity, this 119-kernel set | not run (compile-only batch) |
| runtime parity, sibling 32-kernel set | 31/31 agree on M1 (recorded) |
| macOS metallib reference compare | blocked: no reachable metallib (lease-locked macOS host), no pinned toolchain (reclaim), no JIT cache on Linux |

## 5. Named gaps and the follow-up

1. Rebuild the pinned toolchain on this host (the build recipe is
   README steps 0-1; the previous build completed clean on 2026-11-29).
2. Re-run `m2v-compile` over the 119 rows (1.8 s cold, 0.8 s cached per
   kernel) to refresh the record at the current clspv commit.
3. Under a Mac Studio lease, pull the mlx JIT cache's .metallib outputs for
   a representative op subset and diff function-by-function against the
   lowered SPIR-V reflection (entry names, argument set, workgroup dims).
