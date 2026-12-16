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
`vlmb/repro/repro-results-head.tsv` for the reduced variants — re-run
2026-12-15 against clspv f2b01dd6 + all 22 patches including the newly
committed `apply-producer-ptr-select.py`; the on-disk
`repro-results.txt` predates the `guarded_wg_load_select` pass removal and is
stale).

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
| full parity | 128 |
| SPIR-V invalid, metallib ok | 1 |
| macOS compile fails | 0 |

The one remaining divergence is `vlmA/short_block_affine5_switch_gate_up_fp16_t2_k512_n8_e1_g16`:
a private array of pointers reaches the producer and clspv now fails with the
named fatal `M2V: no SPIR-V type for pointer-typed data (ptr addrspace(1))`
(patch 21's diagnostic) — previously this surfaced as a silent >1200 s
compute-bound hang. Apple's compiler lowers the same source to valid AIR, so
the gap remains in the clspv lowering, not the source.

Resolved 2026-12-15: the 9-row pointer-`OpSelect` family (nvfp4_argmax + the 8
failing `vlmb/repro` variants) is closed by clspv patch 22
`apply-producer-ptr-select.py`, which re-expands the loads feeding each
pointer-typed select into guarded branch+phi diamonds. The script was written and verified 2026-12-08/09 but
sat uncommitted, so no toolchain build carried it until now. All 21 repro
variants and the real kernel now produce `spirv-val`-clean Vulkan 1.3 modules.
The isolation record (which control-flow shapes drove the bug) is preserved in
`../vlmb/repro/README.md`.

## AIR dependency surface

The corpus lowers to 30 distinct `air.*` builtins on the Apple side. The heavy
tail: `air.simd_sum.f32` (84 kernels), `air.wg.barrier` (44),
`air.fast_exp.f32` (34), `air.fast_fmax.f32` (24), converts f32<->i32 (36),
`air.simd_max.f32` (12), `air.simdgroup_matrix_8x8_multiply_accumulate` (5 —
the steel/NAX fragment path), plus `simd_shuffle_*`, `tanh`, `rsqrt`, `fma`,
`simdgroup.barrier` singletons. Every kernel whose AIR footprint uses these
builtins also produced valid SPIR-V except `short_block_affine5_switch_gate_up`
above — i.e. the shim/clspv coverage of the corpus's AIR surface is complete
except for the private-pointer-array give-up.

## Scope

Compile-and-interface parity, verified end to end on both toolchains. Numeric
(output-value) parity is the separate harness in `../PARITY.md`
(`parity_mlx.py` vs `parity_compare.py` on the sibling-kernel set); this table
does not claim dispatch-level numerics for the batch corpus.

## Provenance

- metal2vk HEAD: `502021a` ("README: add The projects ecosystem index", #113); the join re-run at `99927db` (#145) reproduces `parity-table.md` byte for byte — the recorded sweep results the table reads have not moved. Refresh 2026-12-15: re-run on the toolchain CT against clspv f2b01dd6 + all 22 patches flips the 9-row OpSelect family to parity; one spv-fail remains (`short_block_affine5_switch_gate_up`).
- Companion table: `docs/r21-air-spirv-parity.md` (#144) covers the same audit over the mlx wheel's own neural kernels (the 0.32.2 metallib AIR dumps); this table covers the custom-`metal_kernel` corpus — different kernel sets, same verdict column meaning.
- m2v sweep results: recorded TSVs, refreshed 2026-12-15 on a clspv built at
  f2b01dd6 with all 22 patches (`repro-results-head.tsv`, `results-vlmb.tsv`,
  `results-vlmA.tsv`; the on-disk `repro-results.txt` still predates the
  `b412d40` pass removal and is stale — see Method).
- macOS reference host: Apple M1 Ultra, macOS 26.6.2, Xcode 27.2,
  metalfe-32023.922.4 (`env.txt` in the raw capture).
- Commands: `xcrun -sdk macosx metal -I mlxinc -c <src> -o <out>.air`,
  `xcrun -sdk macosx metallib <out>.air -o <out>.metallib`,
  `llvm-nm <out>.air`.
