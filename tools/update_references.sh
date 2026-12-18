#!/bin/sh
# Render the CPU reference images and replace those that are missing or fail the reference limits,
# or all of them with --force.
#   tools/update_references.sh BUILD_DIR [parity.py options, such as --scene NAME or --force]
# Uses BUILD_DIR's rasterminal and rasterminal_compare and builds nothing. The references are the
# CPU backend's images at the avx2 level, so the build must be a portable Release build and the
# CPU must run that level; the script asks the binary which level it runs and refuses any other.
# Ends with the git status of tests/reference for review, when the source is a git work tree.
set -eu

build=${1:?usage: update_references.sh BUILD_DIR [parity.py options]}
shift
repo=$(cd "$(dirname "$0")/.." && pwd)

# A -march=native build reports native, and a CPU without AVX2, FMA and F16C or a forced
# RASTERMINAL_CPU_ISA reports baseline.
bench=$("$build/rasterminal" --no-config --backend cpu --bench 1 --bench-warmup 0 --bench-size 16x16 \
    --bench-json "$repo/tests/fixtures/spot_wide.gltf" 2>/dev/null) || {
    echo "update_references.sh: $build/rasterminal --bench failed" >&2
    exit 2
}
level=$(printf '%s\n' "$bench" | sed -n 's/.*"device":"\([^"]*\)".*/\1/p')
if [ "$level" != avx2 ]; then
    echo "update_references.sh: $build/rasterminal runs the CPU level '$level'; the references are" \
        "avx2 images, which need a portable build (RASTERMINAL_PORTABLE=ON) on an AVX2 CPU" \
        "without RASTERMINAL_CPU_ISA" >&2
    exit 2
fi

status=0
python3 "$repo/tools/parity.py" --rasterminal "$build/rasterminal" --compare "$build/rasterminal_compare" \
    --out "$build/parity-references" --backends cpu --update-references "$@" || status=$?
git -C "$repo" status --short tests/reference 2>/dev/null || true
exit "$status"
