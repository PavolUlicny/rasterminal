# Reference images

The CPU backend's images of the parity scenes and variants at the AVX2 level, one PNG per scene,
camera and variant (`<scene>[.cam<i>][.<variant>].png`), rendered at 320 by 240 with
`--max-anisotropy 1` as every parity render is. `tools/parity.py` compares each run's CPU images
with them under the reference limits. `tools/update_references.sh BUILD_DIR` replaces only the
images that no longer pass, and the diff is reviewed by eye. It needs
a portable Release build on a CPU that runs the avx2 level, and refuses a build that reports any
other level.

A scene or variant without a reference fails the run unless [`pending.txt`](pending.txt) lists it
with the task that completes it. Pending scenes still render and run parity; pending variants do
not render, since the renderer ignores their options so far. The task that completes an entry
deletes it and adds the references in the same change; an entry whose reference exists fails.
