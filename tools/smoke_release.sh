#!/bin/sh
# Run a release binary the way a first user would, including a headless render of a cube.
#   tools/smoke_release.sh BINARY
set -eu

binary=$1
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

"$binary" --version
"$binary" --help > /dev/null
cat > "$dir/cube.obj" <<'OBJ'
v -1 -1 -1
v  1 -1 -1
v  1  1 -1
v -1  1 -1
v -1 -1  1
v  1 -1  1
v  1  1  1
v -1  1  1
f 1 2 3 4
f 5 6 7 8
f 1 5 8 4
f 2 6 7 3
f 4 3 7 8
f 1 2 6 5
OBJ
"$binary" --bench 5 --bench-warmup 1 "$dir/cube.obj"
