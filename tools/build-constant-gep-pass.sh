#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build against the exact LLVM used by opt. Linux shared-lib builds only.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?usage: LLVM_CONFIG=llvm-config-23 tools/build-constant-gep-pass.sh path/to/m2v-constant-gep.so}
llvm_config=${LLVM_CONFIG:-llvm-config}
cxx=${CXX:-c++}
# llvm-config emits a list of flags rather than a single shell argument.
# shellcheck disable=SC2046
"$cxx" -fPIC -shared -O2 $("$llvm_config" --cxxflags) \
  "$root/sweep/llvm/hoist_constant_gep.cpp" \
  $("$llvm_config" --link-shared --ldflags --system-libs --libs core analysis passes) -o "$out"
