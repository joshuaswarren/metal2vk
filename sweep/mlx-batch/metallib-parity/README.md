# R21: AIR->SPIR-V lowering audit — per-op parity against macOS metallib

Audit of the AIR->SPIR-V lowering (the m2v pipeline: metal_stdlib shim -> clang
LLVM IR -> patched clspv -> SPIR-V) for the mlx neural kernel corpus
(`sweep/mlx-batch`, 129 assembled MSL sources from mlx-lm@2184db2,
mlx-vlm@8f5dc3d, mlx-audio@17001a6, mlx-examples@796f5b5) against the macOS
metallib reference outputs — the same sources compiled by Apple's own
toolchain into AIR/metallib.

## Method

Reference capture (macOS): each corpus `.metal` source is compiled the way MLX
compiles it at runtime — `metal::utils()` (the `mlx/backend/metal/kernels/utils.h`
device prelude: `metal_stdlib`, `float16_t`, `complex64_t`, bf16 headers) is
prepended, then `xcrun -sdk macosx metal -c` produces `.air` and
`xcrun -sdk macosx metallib` links `.metallib`. Entry functions and the AIR
builtin dependencies (`U air.*` symbols) are read back out of the bitcode with
`llvm-nm`. Script: `capture.sh`. Raw output: `metallib-results.tsv`.

SPIR-V side: the recorded sweep results (`results.tsv` per family;
`vlmb/repro/repro-results-head.tsv` for the reduced variants — the
post-`b412d40` re-run committed with this table; the on-disk
`repro-results.txt` predates the pass removal and is stale). Two rows of the
recorded results are stale relative to HEAD: `b412d40` removed the unsafe
`guarded_wg_load_select` pass the `spirv_val ok` marks depended on, so the
unpatched-pipeline matrix is used for the repro family, and the
`quantized_verify_nvfp4_argmax` row is re-marked from "ok" to the invalid
pointer `OpSelect` state the removal commit documents ("nvfp4 returns to
unresolved invalid pointer OpSelect", verified v20_single_token exit 5).

Parity verdict per kernel: `parity` = m2v produced valid SPIR-V AND Apple's
toolchain produced a `.metallib` whose `.air` carries the kernel entry symbol;
`spv-fail` = metallib fine, SPIR-V invalid; `metal-fail`/`sig-mismatch` are
the other arms (none occurred).

## Result

| | count |
|---|---:|
| corpus kernels | 129 |
| macOS `metal -c` ok | 129 |
| `.metallib` link ok | 129 |
| entry symbol present in AIR | 129 |
| signature (host_name) match | 129 |
| full parity | 120 |
| SPIR-V invalid, metallib ok | 9 |
| macOS compile fails | 0 |

The 9 divergences are one defect family, not nine: clspv emits a pointer-typed
`OpSelect` that `spirv-val --target-env vulkan1.3` rejects when a guarded
`threadgroup` array load sits inside a data-dependent branch feeding a
loop-carried scalar (`best_index = group_indices[group]` under `if`). Apple's
compiler lowers the same construct to valid AIR on every one of the 9 — so the
divergence is in the clspv lowering, not the source. The affected rows:

- `vlmb/quantized_verify_nvfp4_argmax_t2_k64_n64_fp16` — the real kernel
  (mlx_vlm quantized_verifier.py:1974); unresolved per `b412d40`.
- `vlmb/repro/` full, v1_no_scoring, v16, v19_v20 — all variants fail.
- `vlmb/repro/` v2_v3_v4, v5_v6_v7, v11_v12, v13_v14_v15 — mixed; the
  validating variants are exactly the ones whose control flow keeps the
  threadgroup load outside the guarded branch (v7/v10/v12/v14/v15/v17/v18
  pattern documented in `../vlmb/repro/README.md`).

## AIR dependency surface

The corpus lowers to 30 distinct `air.*` builtins on the Apple side. The heavy
tail: `air.simd_sum.f32` (84 kernels), `air.wg.barrier` (44),
`air.fast_exp.f32` (34), `air.fast_fmax.f32` (24), converts f32<->i32 (36),
`air.simd_max.f32` (12), `air.simdgroup_matrix_8x8_multiply_accumulate` (5 —
the steel/NAX fragment path), plus `simd_shuffle_*`, `tanh`, `rsqrt`, `fma`,
`simdgroup.barrier` singletons. Every kernel whose AIR footprint uses these
builtins also produced valid SPIR-V except the OpSelect family above — i.e.
the shim/clspv coverage of the corpus's AIR surface is complete except for
control-flow-over-guarded-threadgroup-load.

## Scope

Compile-and-interface parity, verified end to end on both toolchains. Numeric
(output-value) parity is the separate harness in `../PARITY.md`
(`parity_mlx.py` vs `parity_compare.py` on the sibling-kernel set); this table
does not claim dispatch-level numerics for the batch corpus.

## Provenance

- metal2vk HEAD: `502021a` ("README: add The projects ecosystem index", #113); the join re-run at `99927db` (#145) reproduces `parity-table.md` byte for byte — the recorded sweep results the table reads have not moved.
- Companion table: `docs/r21-air-spirv-parity.md` (#144) covers the same audit over the mlx wheel's own neural kernels (the 0.32.2 metallib AIR dumps); this table covers the custom-`metal_kernel` corpus — different kernel sets, same verdict column meaning.
- m2v sweep results: recorded TSVs at HEAD, plus `repro-results-head.tsv`
  for the unpatched repro matrix (the on-disk `repro-results.txt` and the
  `results-vlmb.tsv` rows for the nvfp4 family predate the `b412d40` pass
  removal and are stale — see Method).
- macOS reference host: Apple M1 Ultra, macOS 26.6.2, Xcode 27.2,
  metalfe-32023.922.4 (`env.txt` in the raw capture).
- Commands: `xcrun -sdk macosx metal -I mlxinc -c <src> -o <out>.air`,
  `xcrun -sdk macosx metallib <out>.air -o <out>.metallib`,
  `llvm-nm <out>.air`.
