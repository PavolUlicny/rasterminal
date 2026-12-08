#!/bin/sh
# Build the Linux release binary into build/ and check what it needs from the system.
#   tools/build_release_linux.sh
# Run it in the manylinux_2_28 image that release.yml and ci.yml name: the glibc it builds against
# is the oldest the binary runs on, and the check fails if anything needs a newer one.
set -eu

floor=GLIBC_2.28

cmake -B build -DCMAKE_BUILD_TYPE=Release -DRASTERMINAL_PORTABLE=ON -DRASTERMINAL_STATIC_LIBSTDCXX=ON
cmake --build build -j"$(nproc)"

ldd build/rasterminal
if ldd build/rasterminal | grep -E 'libstdc\+\+|libgcc_s'; then
  echo "ERROR: the release binary links the C++ runtime dynamically" >&2
  exit 1
fi
newest=$(objdump -T build/rasterminal | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -n 1)
if [ "$(printf '%s\n%s\n' "$newest" "$floor" | sort -V | tail -n 1)" != "$floor" ]; then
  echo "ERROR: the release binary needs $newest, newer than $floor" >&2
  exit 1
fi
echo "OK: needs $newest at most"
