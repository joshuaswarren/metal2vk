#!/bin/bash
# metal2vk: Metal kernel (through the metal_stdlib shim, C++ for OpenCL) -> LLVM IR (clang) -> Vulkan SPIR-V (clspv).
# Usage: compile.sh OUTDIR [case ...]
# env: UZU_ROOT (uzu checkout), CLSPV (patched clspv binary), CLANG, OPT (LLVM opt of the same version as clang),
#      M2V_DEFS (extra clang flags, e.g. -DM2V_NO_COOPMAT, and -DM2V_BITFIELD_EXTRACT for packed SPIR-V arithmetic),
#      M2V_CONSTANT_GEP_PLUGIN (optional LLVM pass plugin for invariant constant-buffer addresses),
#      M2V_OPT (clang optimisation flags; default is the typed-GEP route below; the old route is
#      M2V_OPT="-O2 -fno-slp-vectorize -fno-vectorize -mllvm -inline-threshold=100000")
# clang is the front end because it accepts the generic-address-space-free C++ for OpenCL dialect that makes Metal's `thread`
# qualifier work (see include/metal_stdlib); clspv then lowers the IR, including the m2v_mma_f32 cooperative matrix builtin.
#
# Typed-GEP route (default). clang's own optimiser (InstCombine) rewrites typed `getelementptr float` into byte-offset
# `getelementptr i8` forms. clspv's pointer passes then lose the element type: vector fragment loads become 8 byte loads per lane (the
# 8x8 tile matmul runs 4x slower) and uzu's Gemm ends in an OpPhi of a float pointer and a [4 x i8] pointer that fails validation.
# So the IR stays typed: clang -O0 without optnone; clang marks every -O0 function noinline, which keeps closure allocas and generic
# address space `this` pointers alive and makes clspv's SimplifyPointerBitcast pass loop, so noinline is dropped and LLVM's own inliner
# plus SROA run (no InstCombine) before clspv optimises. The inliner step runs whenever the flags are -O0.
set -u
OUT=${1:?outdir}
shift
H=$(cd "$(dirname "$0")" && pwd)
UZU_ROOT=${UZU_ROOT:?set UZU_ROOT to a uzu checkout}
CLSPV=${CLSPV:-$HOME/scratch/metal2vk/clspv/build/bin/clspv}
CLANG=${CLANG:-clang}
OPT=${OPT:-opt}
FE_OPT=${M2V_OPT:--O0 -Xclang -disable-O0-optnone}
K=$UZU_ROOT/crates/uzu-engine/src/backends/metal/kernel
CASES=${*:-activation softmax tilematmul tilematmul_rt gemm}
mkdir -p "$OUT"
for c in $CASES; do
  echo "== $c"
  # a failed compile must not leave the previous run's module for a later step to pick up
  rm -f -- "$OUT/$c.ll" "$OUT/$c.spv" "$OUT/$c.json"
  # physical-storage-buffer mode (opt-in): M2V_PSB_CASES is a list of case-name substrings; a matching case is
  # compiled as a 64-bit module (clang --target=spir64, clspv --arch=spir64 --physical-storage-buffers), which is
  # the only way to express a buffer of raw device addresses (Metal `device const ExpertPtrs* table`). Every other
  # case keeps the 32-bit module, byte for byte.
  PSB=0
  for p in ${M2V_PSB_CASES:-}; do case "$c" in *"$p"*) PSB=1 ;; esac; done
  # shellcheck disable=SC2086
  "$CLANG" --target=$( [ "$PSB" = 1 ] && echo spir64 || echo spir ) -x cl -cl-std=clc++2021 -Xclang -finclude-default-header \
    -cl-ext=-__opencl_c_generic_address_space $FE_OPT -fno-strict-return -cl-kernel-arg-info -w ${M2V_DEFS:-} \
    -I"$H/include" -I"$K" -I"$K/generated" -S -emit-llvm "$H/cases/$c.cl" -o "$OUT/$c.ll" 2>&1 | head -"${LINES_MAX:-20}"
  [ -s "$OUT/$c.ll" ] || continue
  case "$FE_OPT" in
    *-O0*)
      sed -i -E 's/\bnoinline\b//g' "$OUT/$c.ll"
      "$OPT" -passes='cgscc(inline),function(sroa,early-cse,simplifycfg)' -inline-threshold=100000 -S "$OUT/$c.ll" -o "$OUT/$c.opt.ll" 2>&1 \
        | grep -v "failed to create target machine" | head -5
      [ -s "$OUT/$c.opt.ll" ] && mv "$OUT/$c.opt.ll" "$OUT/$c.ll"
      ;;
  esac
  if [ -n "${M2V_CONSTANT_GEP_PLUGIN:-}" ]; then
    "$OPT" -load-pass-plugin "$M2V_CONSTANT_GEP_PLUGIN" -passes='function(m2v-hoist-constant-gep),verify' \
      -S "$OUT/$c.ll" -o "$OUT/$c.gep.ll" || exit 1
    mv "$OUT/$c.gep.ll" "$OUT/$c.ll"
  fi
  case " ${M2V_DEFS:-} " in
    *" -DM2V_PRIVATE_SCRATCH_SSA "*)
      promoted=$(python3 "$H/sweep/private_scratch_ssa.py" "$OUT/$c.ll") || continue
      if [ "$promoted" != 0 ]; then
        "$OPT" -passes='function(mem2reg,instsimplify,dce),verify' -S "$OUT/$c.ll" -o "$OUT/$c.ll" || continue
      fi ;;
  esac

  # scoped-alias metadata (and the noalias.scope.decl calls that carry its domains) is in a form the LLVM inside clspv rejects; it is
  # only an optimisation hint
  sed -i -E 's/, !(alias\.scope|noalias) ![0-9]+//g; /llvm\.experimental\.noalias\.scope\.decl/d' "$OUT/$c.ll"
  if [ -z "${M2V_KEEP_BARRIERS:-}" ]; then
    python3 "$H/sweep/coalesce_barriers.py" "$OUT/$c.ll" || exit 1
  fi
  # the shim's bfloat is a real __bf16 on clang 20+; clspv rejects that LLVM type, so retype it to i16 first (no-op otherwise)
  grep -qE '(^|[^A-Za-z0-9_.])bfloat\b' "$OUT/$c.ll" && python3 "$H/sweep/bfloat_to_i16.py" "$OUT/$c.ll"
  # an overflow check on a widened product, and a threadgroup array of bfloat vectors addressed by element (no-ops otherwise)
  python3 "$H/sweep/mul_overflow_check.py" "$OUT/$c.ll"
  python3 "$H/sweep/threadgroup_vectors_to_scalars.py" "$OUT/$c.ll"
  # a memcpy between distinct address spaces aborts clspv's intrinsics pass; expand it first (no-op otherwise);
  # a PSB case copies pointer-valued rows as pointers, then drops the dead row-copy structs and promotes the
  # surviving pointer arrays to slot allocas (clspv's producer has no SPIR-V type for pointer-typed storage)
  grep -q '@llvm.memcpy' "$OUT/$c.ll" && python3 "$H/sweep/memcpy_mixed_as.py" $( [ "$PSB" = 1 ] && echo --ptr-copies ) "$OUT/$c.ll" || true
  if [ "$PSB" = 1 ]; then
    "$OPT" -passes='function(dse,dce,sroa,early-cse,simplifycfg)' -S "$OUT/$c.ll" -o "$OUT/$c.ll"
    python3 "$H/sweep/psb_promote_ptr_arrays.py" "$OUT/$c.ll"
    python3 "$H/sweep/psb_ptr_to_int.py" "$OUT/$c.ll"
  fi
  # a private array of pointers (buffer-select table) is not representable by clspv; promote it (no-op otherwise)
  grep -qE 'alloca \[[0-9]+ x ptr addrspace\([0-9]+\)\]' "$OUT/$c.ll" && python3 "$H/sweep/promote_ptr_arrays.py" "$OUT/$c.ll" || true
  # pointer members of kernel argument structs are inexpressible on 32-bit Vulkan; hoist the
  # loaded ones to buffer arguments and retype the dead ones (no-op otherwise)
  grep -qE '^%[A-Za-z0-9_.]+ = type \{.*ptr addrspace' "$OUT/$c.ll" && python3 "$H/sweep/hoist_struct_ptr_args.py" "$OUT/$c.ll" || true
  # iv*factor muls become a stepping phi + one add per iteration; trivial phis collapse (no-op otherwise)
  python3 "$H/sweep/iv_strength.py" "$OUT/$c.ll"
  # dead stack slots and generic-AS cast round trips (no-op otherwise); last so it collects
  # leftovers of the passes above — fewer instructions and private slots for clspv to emit
  python3 "$H/sweep/dead_alloca.py" "$OUT/$c.ll"
  PSB_FLAGS=$( [ "$PSB" = 1 ] && echo "--arch=spir64 --physical-storage-buffers" || true )
  # shellcheck disable=SC2086
  "$CLSPV" -x ir --cl-std=CLC++2021 --fp16 --inline-entry-points --spv-version=1.5 --long-vector $PSB_FLAGS "$OUT/$c.ll" -o "$OUT/$c.spv" > "$OUT/$c.clspv.log" 2>&1
  grep -v "^warning: \(overriding the module target\|Linking two modules\)" "$OUT/$c.clspv.log" | grep -v "^$" | head -"${LINES_MAX:-20}"
  # a pointer pass that gave up leaves a half rewritten module that clspv still compiles into wrong code: keep no SPIR-V.
  # M2V-GIVEUP marks every give-up/skip path of the pointer-bitcast pass; a module that hit one is not provably correct.
  if grep -qE "did not converge|M2V-GIVEUP:" "$OUT/$c.clspv.log"; then echo "clspv pointer pass gave up for $c: the module would be miscompiled, no SPIR-V kept"; rm -f "$OUT/$c.spv"; fi
  case " ${M2V_DEFS:-} " in
    *" -DM2V_BITFIELD_EXTRACT "*)
      if [ -s "$OUT/$c.spv" ] && ! python3 "$H/sweep/spv_bitfields.py" "$OUT/$c.spv"; then
        rm -f "$OUT/$c.spv"
        continue
      fi ;;
  esac
  case " ${M2V_DEFS:-} " in
    *" -DM2V_PACKED_SUBGROUP_RELAY "*)
      if [ -s "$OUT/$c.spv" ] && ! python3 "$H/sweep/spv_packed_relay.py" "$OUT/$c.spv"; then
        rm -f "$OUT/$c.spv"
        continue
      fi ;;
  esac
  if [ -s "$OUT/$c.spv" ]; then
    case " ${M2V_DEFS:-} " in
      *" -DM2V_SUBGROUP_VOTE_FOLD "*) python3 "$H/sweep/spv_subgroup_vote.py" "$OUT/$c.spv" ;;
    esac
    python3 "$H/sweep/spv_vector.py" "$OUT/$c.spv" > "$OUT/$c.vector.json" || exit 1
  fi
  case " ${M2V_DEFS:-} " in
    *" -DM2V_PACKED_FIELD_INSERT "*)
      if [ -s "$OUT/$c.spv" ] && ! python3 "$H/sweep/spv_insert.py" "$OUT/$c.spv"; then
        rm -f "$OUT/$c.spv"
        continue
      fi ;;
  esac
  case " ${M2V_DEFS:-} " in
    *" -DM2V_FORWARD_WORKGROUP_READS "*)
      if [ -s "$OUT/$c.spv" ] && ! python3 "$H/sweep/spv_workgroup_reads.py" "$OUT/$c.spv"; then
        rm -f "$OUT/$c.spv"
        continue
      fi ;;
  esac
  case " ${M2V_DEFS:-} " in
    *" -DM2V_BATCH_WORKGROUP_ATOMICS "*)
      if [ -s "$OUT/$c.spv" ] && ! python3 "$H/sweep/spv_workgroup_atomics.py" "$OUT/$c.spv"; then
        rm -f "$OUT/$c.spv"
        continue
      fi ;;
  esac
  case " ${M2V_DEFS:-} " in
    *" -DM2V_PAD_STRIDED_TILE "*)
      if [ -s "$OUT/$c.spv" ] && ! python3 "$H/sweep/spv_strided_tile.py" "$OUT/$c.spv"; then
        rm -f "$OUT/$c.spv"
        continue
      fi ;;
  esac
  case " ${M2V_DEFS:-} " in
    *" -DM2V_SUBGROUP_ATOMIC_COALESCE "*)
      if [ -s "$OUT/$c.spv" ] && ! python3 "$H/sweep/spv_subgroup_atomic_coalesce.py" "$OUT/$c.spv"; then
        rm -f "$OUT/$c.spv"
        continue
      fi ;;
  esac
  case " ${M2V_DEFS:-} " in
    *" -DM2V_FUSE_WORKGROUP_PHASES "*)
      if [ -s "$OUT/$c.spv" ] && ! python3 "$H/sweep/spv_workgroup_phases.py" "$OUT/$c.spv"; then
        rm -f "$OUT/$c.spv"
        continue
      fi ;;
  esac
  case " ${M2V_DEFS:-} " in
    *" -DM2V_FAST_RUNTIME_DIV "*)
      if [ -s "$OUT/$c.spv" ] && ! python3 "$H/sweep/spv_fast_div.py" "$OUT/$c.spv"; then
        rm -f "$OUT/$c.spv"
        continue
      fi ;;
  esac
  case " ${M2V_DEFS:-} " in
    *" -DM2V_FOLD_RADIX_ADDRESSES "*)
      if [ -s "$OUT/$c.spv" ] && ! python3 "$H/sweep/spv_radix.py" "$OUT/$c.spv"; then
        rm -f "$OUT/$c.spv"
        continue
      fi ;;
  esac
  [ -s "$OUT/$c.spv" ] && { spirv-val --target-env vulkan1.3 "$OUT/$c.spv" 2>&1 | head -5; echo "spirv-val rc=${PIPESTATUS[0]} size=$(stat -c %s "$OUT/$c.spv")"; }
  # clspv drops unused arguments, so bindings and push offsets differ per module: write the reflection next to the module
  [ -s "$OUT/$c.spv" ] && python3 "$H/m2v-reflect.py" "$OUT/$c.spv" > "$OUT/$c.json" 2> /dev/null
done
