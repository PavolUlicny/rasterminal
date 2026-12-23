#!/bin/sh
# Render the CPU reference images and replace those that are missing or fail the reference limits,
# or all of them with --force.
#   tools/update_references.sh BUILD_DIR [parity.py options, such as --scene NAME or --force]
# Uses BUILD_DIR's rasterminal and rasterminal_compare and builds nothing. The references are the
# CPU backend's images at the AVX2 level, so the build must be a portable Release build and the
# CPU must run that level; the script reads the build's settings, asks the binary which level it runs
# and refuses any other.
# Ends with the git status of tests/reference for review, when the source is a git work tree.
set -eu

build=${1:?usage: update_references.sh BUILD_DIR [parity.py options]}
shift
repo=$(cd "$(dirname "$0")/.." && pwd)

# A -march=native build may run the same level, but compiles the rest of the program for this machine.
if ! grep -qs '^RASTERMINAL_PORTABLE:BOOL=\(ON\|1\|TRUE\|YES\)$' "$build/CMakeCache.txt" ||
    ! grep -qs '^CMAKE_BUILD_TYPE:[A-Z]*=Release$' "$build/CMakeCache.txt"; then
    echo "update_references.sh: $build is not a Release build with RASTERMINAL_PORTABLE=ON" >&2
    exit 2
fi
bench=$("$build/rasterminal" --no-config --backend cpu --bench 1 --bench-warmup 0 --bench-size 16x16 \
    --bench-json "$repo/tests/fixtures/spot_wide.gltf" 2>/dev/null) || {
    echo "update_references.sh: $build/rasterminal --bench failed" >&2
    exit 2
}
level=$(printf '%s\n' "$bench" | sed -n 's/.*"device":"\([^"]*\)".*/\1/p')
if [ "$level" != AVX2 ]; then
    echo "update_references.sh: $build/rasterminal runs the CPU level '$level'; the references are" \
        "AVX2 images, which need an AVX2 CPU and no RASTERMINAL_CPU_ISA" >&2
    exit 2
fi

status=0
python3 "$repo/tools/parity.py" --rasterminal "$build/rasterminal" --compare "$build/rasterminal_compare" \
    --out "$build/parity-references" --backends cpu --update-references "$@" || status=$?
git -C "$repo" status --short tests/reference 2>/dev/null || true
exit "$status"
