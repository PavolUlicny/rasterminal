#!/bin/sh
# Render the CPU reference images and replace those that changed (PLAN 9.3).
#   tools/update_references.sh BUILD_DIR [parity.py options, such as --scene NAME or --force]
# Uses BUILD_DIR's rasterminal and rasterminal_compare and builds nothing. The references are the
# CPU backend's AVX2 images, so this runs only on an x86-64 Linux host with AVX2, FMA and F16C,
# without RASTERMINAL_CPU_ISA. Ends with the git status of tests/reference for review.
set -eu

build=${1:?usage: update_references.sh BUILD_DIR [parity.py options]}
shift
repo=$(cd "$(dirname "$0")/.." && pwd)

if [ "$(uname -s)-$(uname -m)" != Linux-x86_64 ]; then
    echo "update_references.sh: the references are AVX2 images; run this on x86-64 Linux" >&2
    exit 2
fi
for flag in avx2 fma f16c; do
    if ! grep -qw "$flag" /proc/cpuinfo; then
        echo "update_references.sh: this CPU lacks $flag, so it cannot render the AVX2 references" >&2
        exit 2
    fi
done
if [ -n "${RASTERMINAL_CPU_ISA+set}" ]; then
    echo "update_references.sh: unset RASTERMINAL_CPU_ISA; the references are rendered at the AVX2 level" >&2
    exit 2
fi

status=0
python3 "$repo/tools/parity.py" --rasterminal "$build/rasterminal" --compare "$build/rasterminal_compare" \
    --out "$build/parity-references" --backends cpu --update-references "$@" || status=$?
git -C "$repo" status --short tests/reference
exit "$status"
