#!/bin/sh
# Run a release binary the way a first user would: a headless bench and a PNG render of a cube on
# the backend it picks itself, on the CPU backend and, when GPU is given, on the device that
# --gpu GPU selects, such as llvmpipe for lavapipe or metal for the first Metal device.
#   tools/smoke_release.sh BINARY [GPU]
set -eu

binary=$1
gpu=${2:-}
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

"$binary" --version
"$binary" --help > /dev/null
"$binary" --formats > /dev/null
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

render() {
  "$binary" --bench 5 --bench-warmup 1 --bench-size 320x240 "$@" "$dir/cube.obj"
  rm -f "$dir/cube.png"
  "$binary" --output "$dir/cube.png" --size 320x240 "$@" "$dir/cube.obj"
  test -s "$dir/cube.png"
}

"$binary" --info "$dir/cube.obj"
render
render --backend cpu
if [ -n "$gpu" ]; then
  render --backend gpu --gpu "$gpu"
fi
