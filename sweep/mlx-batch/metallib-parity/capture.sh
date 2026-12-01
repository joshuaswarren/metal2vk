#!/bin/zsh
# R21 metallib reference capture, run on a macOS host with the Xcode toolchain.
# Ships as sweep/mlx-batch/metallib-parity/capture.sh; run from a directory that
# holds corpus/ (each corpus .metal file prefixed with
# '#include "mlx/backend/metal/kernels/utils.h"' — metal::utils() is what MLX
# prepends to every custom kernel before newLibraryWithSource) and mlxinc/
# (the pinned mlx/backend/metal/kernels header tree as include root).
cd "$(dirname "$0")" || exit 1
LLVMNM=$(xcrun -f llvm-nm)
mkdir -p air metallib
{
  printf 'sw_vers: '; sw_vers -productVersion
  printf 'metal: '; xcrun -sdk macosx metal --version 2>&1 | head -1
  printf 'xcode: '; xcodebuild -version 2>&1 | head -1
  printf 'chip: '; sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown
} > env.txt
printf 'file\tmetal_rc\tmetallib_rc\tentries\tair_deps\tfirst_error\n' > results.tsv
find corpus -name '*.metal' | sort | while read f; do
  rel=${f#corpus/}; tag=${rel%.metal}; tag=${tag//\//__}
  err=$(xcrun -sdk macosx metal -I mlxinc -c "$f" -o "air/$tag.air" 2>&1)
  rc=$?
  first=$(print -r -- "$err" | grep -m1 'error:' | cut -c1-160)
  entries='' deps='' mrc='-'
  if [ $rc -eq 0 ]; then
    entries=$("$LLVMNM" "air/$tag.air" 2>/dev/null | awk '$2=="T"{print $3}' | paste -sd, -)
    deps=$("$LLVMNM" "air/$tag.air" 2>/dev/null | awk '$1=="U"{print $2}' | grep '^air\.' | sort -u | paste -sd, -)
    xcrun -sdk macosx metallib "air/$tag.air" -o "metallib/$tag.metallib" 2>/dev/null
    mrc=$?
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$rel" "$rc" "$mrc" "$entries" "$deps" "$first" >> results.tsv
  echo "$rel $rc"
done
