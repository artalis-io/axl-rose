#!/bin/sh
# Reproduces the CRust run on the Xlm Rose loader (verdicts.json): Xlm Rose
# 8573a27, CRust 99b0e1f, macOS arm64 with Homebrew LLVM 22.1.8.
# usage: XLM=/path/to/xlm-rose CRUST=/path/to/crust LEAN=/path/to/lean-4.19.0/bin/lean \
#        sh formal/crust/reproduce.sh WORKDIR
set -eu
W=${1:?workdir}; HERE=$(cd "$(dirname "$0")" && pwd)
LLVM=${LLVM:-/opt/homebrew/opt/llvm}; SDK=$(xcrun --show-sdk-path)
mkdir -p "$W/xlm" "$W/crust-src" "$W/mutants"
git -C "$XLM" archive 8573a27 | tar -x -C "$W/xlm"
git -C "$CRUST" archive 99b0e1f | tar -x -C "$W/crust-src"
cmake -S "$W/crust-src" -B "$W/build" -DCMAKE_PREFIX_PATH="$LLVM" -DCMAKE_C_COMPILER="$LLVM/bin/clang" \
  -DCMAKE_CXX_COMPILER="$LLVM/bin/clang++" -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$W/build" -j4
# Negative controls: each diff applied to a copy of the 8573a27 file.
mutant() { mkdir -p "$W/mutants/$1"; patch -s -o "$W/mutants/$1/$(basename "$2")" "$W/xlm/$2" < "$HERE/mutants/$1.diff"; }
mutant m1_std_release_double_free src/core/foundation.c
mutant m2_std_release_leak src/core/foundation.c
mutant m3_std_release_wrong_argument src/core/foundation.c
mutant m4_safetensors_sorted_leak src/model/safetensors.c
mutant m5_json_array_items_leak src/core/json.c
R="python3 -I $HERE/run.py --crust-build $W/build --xlm $W/xlm --lean $LEAN --sdk $SDK"
$R --out "$W/results/loader"
M=$W/mutants
$R --out "$W/results/mutants" --only NONE \
  --extra m1_std_release_double_free "$M/m1_std_release_double_free/foundation.c" std_release contracts/std_release.json \
  --extra m2_std_release_leak "$M/m2_std_release_leak/foundation.c" std_release contracts/std_release.json \
  --extra m3_std_release_wrong_argument "$M/m3_std_release_wrong_argument/foundation.c" std_release contracts/std_release.json \
  --extra m4_safetensors_sorted_leak "$M/m4_safetensors_sorted_leak/safetensors.c" xlm_safetensors_parse contracts/xlm_safetensors_parse.json \
  --extra m5_json_array_items_leak "$M/m5_json_array_items_leak/json.c" parse_array contracts/parse_array.json
$R --out "$W/results/interface" --only NONE \
  --extra vec_finish_allocator_interface src/core/json.c vec_finish contracts/json_allocator_interface.json \
  --extra safetensors_allocator_interface src/model/safetensors.c xlm_safetensors_parse contracts/safetensors_allocator_interface.json \
  --extra malloc_free_interface src/model/safetensors.c xlm_safetensors_parse contracts/malloc_free_interface.json
# The native configured route and the annotation checker, for the record (both refuse):
"$W/build/src/frontend/crust" verify --function std_release --contracts "$HERE/contracts/std_release.json" \
  -I "$W/xlm/include" -I "$W/xlm/src/core" --system "$SDK/usr/include" "$W/xlm/src/core/foundation.c" || true
"$W/build/src/frontend/crust" check "$W/xlm/src/core/foundation.c" || true
