# Reference images

The CPU backend's images of the parity scenes and variants at the AVX2 level, one PNG per scene,
camera and variant (`<scene>[.cam<i>][.<variant>].png`), rendered at 320 by 240. `tools/parity.py`
compares each run's CPU images with them under the reference limits. `tools/update_references.sh
BUILD_DIR` replaces only the images that no longer pass, and the diff is reviewed by eye.
