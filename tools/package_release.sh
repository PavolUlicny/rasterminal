#!/bin/sh
# Pack a release binary with the files that go beside it into NAME.tar.gz, or NAME.zip on Windows.
# Vendor licenses require THIRD_PARTY_NOTICES there.
#   tools/package_release.sh BINARY NAME
set -eu

binary=$1
name=$2
root=$(dirname "$0")/..

mkdir "$name"
cp "$binary" "$root/LICENSE" "$root/THIRD_PARTY_NOTICES" "$root/README.md" "$name/"
cp -r "$root/docs" "$name/"
case $(uname -s) in
MINGW* | MSYS*)
  cmake -E tar cf "$name.zip" --format=zip "$name"
  ;;
Darwin)
  cp "$root/man/rasterminal.1" "$name/"
  # Without these, tar archives the files' extended attributes, some as extra ._ entries.
  tar --no-mac-metadata --no-xattrs -czf "$name.tar.gz" "$name"
  ;;
*)
  cp "$root/man/rasterminal.1" "$name/"
  tar -czf "$name.tar.gz" "$name"
  ;;
esac
