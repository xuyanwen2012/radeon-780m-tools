#!/usr/bin/env bash
# Build AMD's decoder for the thread traces in .rgp files, which rgp_report.py uses. Runs on the desktop, without root:
#   ~/tools/rocprof-trace-decoder-COMMIT   the library and its Python bindings (MIT licence)
# The patch adds two kinds of tokens that RADV records for RGP and AMD's own profiler does not. Without it the decoder
# loses its place at the first one and returns nonsense. Undo: delete the folder.
set -euo pipefail

commit=6469534dfe67a45f9d03ac7121d78ab24c01be4f # 2026-12-23
here=$(dirname "$(realpath "$0")")
out=$HOME/tools/rocprof-trace-decoder-${commit:0:7}
[ ! -e "$out" ] || { echo "already there: $out"; exit; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
git init -q
git remote add origin https://github.com/ROCm/rocm-systems.git
git sparse-checkout set projects/rocprof-trace-decoder
git fetch -q --depth 1 --filter=blob:none origin "$commit"
git checkout -q FETCH_HEAD
git apply "$here/radv-tokens.patch"
cmake -S projects/rocprof-trace-decoder -B build -DCMAKE_BUILD_TYPE=Release -DUSE_LLVM_DISASM=OFF -DDISABLE_COMGR=ON >cmake.log
cmake --build build -j 8 >build.log || { tail -20 build.log; exit 1; }

mkdir -p "$work/out/lib"
cp build/lib/librocprof-trace-decoder.so "$work/out/lib/"
cp -r projects/rocprof-trace-decoder/{python,LICENSE} "$work/out/"
mkdir -p "$(dirname "$out")"
mv "$work/out" "$out"
echo "installed: $out"
