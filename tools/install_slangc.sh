#!/bin/sh
# Download the pinned slangc release for this machine, check its SHA-256 and unpack it.
#   tools/install_slangc.sh DIR
# Unpacks into DIR and prints DIR/bin, the directory to put on PATH, in Windows form on Windows.
# The version must match RASTERMINAL_SLANG_VERSION in cmake/slang.cmake.
set -eu

version=2026.22.1
dir=${1:?usage: install_slangc.sh DIR}

case "$(uname -s)-$(uname -m)" in
Linux-x86_64)
    asset=linux-x86_64-glibc-2.28
    sha=0c0e243ac15b7878237e6854313f45c791408227d5bc634f3ad1ac487edbfaf5
    ;;
Linux-aarch64)
    asset=linux-aarch64-glibc-2.28
    sha=fb603ad10e8558874a298b2a701d212ed135f6e6236cf9a7011563f44de7312f
    ;;
Darwin-arm64)
    asset=macos-aarch64
    sha=1d5370a07be409b94685ea4bd84b7bd191313a6b1fae8795f451009bc0dc3fd7
    ;;
Darwin-x86_64)
    asset=macos-x86_64
    sha=4288c32f577d2444b211f6d40f490bfe73276c48ffc5bb8ce90e4ff29b209d2b
    ;;
MINGW*-x86_64 | MSYS*-x86_64 | CYGWIN*-x86_64)
    asset=windows-x86_64
    sha=0e826d17396e734f6cf0e12f47f991e76ea69c8a88aaef74b8a04a0010240db5
    ;;
MINGW*-aarch64 | MSYS*-aarch64 | CYGWIN*-aarch64)
    asset=windows-aarch64
    sha=10e00712cdd29f35b32c82717b1f3bbfe4a3327ff74a9e92d48bf0874935ff8c
    ;;
*)
    echo "install_slangc.sh: no pinned slangc build for $(uname -s) $(uname -m)" >&2
    exit 1
    ;;
esac

case "$asset" in
linux-*)
    if ldd --version 2>&1 | grep -q musl; then
        echo "install_slangc.sh: this slangc is built for glibc; on musl it needs the gcompat and libstdc++ packages" >&2
    fi
    ;;
esac

file=slang-$version-$asset.tar.gz
url=https://github.com/shader-slang/slang/releases/download/v$version/$file
mkdir -p "$dir"
# Work inside DIR: GNU tar reads a drive letter in a Windows path as a remote host.
cd "$dir"
curl -fsSL --retry 3 -o "$file" "$url"
if command -v sha256sum >/dev/null 2>&1; then
    actual=$(sha256sum "$file" | cut -d' ' -f1)
else
    actual=$(shasum -a 256 "$file" | cut -d' ' -f1)
fi
if [ "$actual" != "$sha" ]; then
    echo "install_slangc.sh: $file has SHA-256 $actual, expected $sha" >&2
    exit 1
fi
tar -xzf "$file"
rm "$file"
bin=$(pwd)/bin
# Windows programs, CMake and PowerShell among them, need the Windows form of the path.
if command -v cygpath >/dev/null 2>&1; then
    bin=$(cygpath -w "$bin")
fi
echo "$bin"
