# Vendored libraries

Each library is vendored as a header, source subset or full tree according to the
project's needs. Do not edit vendored files by hand: the only changes are the ones a recipe
below makes, such as removing the banner from Draco's generated feature header.
`vendor/.clang-format` disables formatting and `.gitattributes` suppresses their diffs.

Run the commands below from the repository root unless a recipe changes directory.
Run the update recipes in Bash. They rely on brace expansion and word splitting
of unquoted variables. Replace placeholder tags and destination paths before
running a recipe.

After any update, remove the old `build` directory, then rebuild and test:

```bash
rm -rf build
cmake -B build
cmake --build build --target check -j
```

| Library | Version | Commit | Upstream | License |
| --- | --- | --- | --- | --- |
| Assimp | v6.0.6 | `a79ff6bbce54d3e01186a918dc6374ed55317426` | <https://github.com/assimp/assimp> | BSD-3-Clause plus bundled-component licenses |
| stb_image | v2.30 | `31c1ad37456438565541f4919958214b6e762fb4` | <https://github.com/nothings/stb> | MIT / Unlicense, dual-licensed |
| cgltf | master, post-v1.15 | `85cd62382dfea638278962690cf515023f33ed00` | <https://github.com/jkuhlmann/cgltf> | MIT |
| meshoptimizer | v1.1 | `dc9d09ed83e1004aef47a1c3c597e0ec64848a37` | <https://github.com/zeux/meshoptimizer> | MIT |
| draco | 1.5.9 | `554628821c3448319d7d4ae48db170b8c63e1aaf` | <https://github.com/google/draco> | Apache-2.0 |
| basis_universal, `vendor/basisu/` | v2_50 | `9bebe16726b3a61c8c213eeee3b7cffb462ef34e` | <https://github.com/BinomialLLC/basis_universal> | Apache-2.0 |
| zstd decode amalgamation | bundled with basis_universal `v2_50` | `9bebe16726b3a61c8c213eeee3b7cffb462ef34e` | <https://github.com/BinomialLLC/basis_universal> with a vendored copy of <https://github.com/facebook/zstd> | BSD-3-Clause |
| libwebp decode subset, `vendor/libwebp/` | v1.6.0 | `4fa21912338357f89e4fd51cf2368325b59e9bd9` | <https://chromium.googlesource.com/webm/libwebp> | BSD-3-Clause + PATENTS |
| miniz release amalgamation | 3.1.2 | `77d0dce8627735138c51770d1799a1ef48f2117d` | <https://github.com/richgel999/miniz> | MIT |
| ufbx | v0.25.0 | `29903ab594e6c569e41ec1bf683aff23a5356116` | <https://github.com/ufbx/ufbx> | MIT / Unlicense, dual-licensed |
| jsmn | master, post-v1.1.0 | `25647e692c7906b96ffd2b05ca54c097948e879c` | <https://github.com/zserge/jsmn> | MIT |
| bcdec | v0.985, untagged | `80859ed3b7afb1c527a2a99d70c61457bea72d0c` | <https://github.com/iOrange/bcdec> | MIT / Unlicense, dual-licensed |
| Highway, dispatch and operations only, `vendor/highway/` | 1.4.0 | `2607d3b5b0113992fe84d3848859eae13b3b52c1` | <https://github.com/google/highway> | Apache-2.0 OR BSD-3-Clause |
| tinyexr, single header | v3.4.0 | `9b565f64599fe25accf6ba41245c07587c4fa7f4` | <https://github.com/syoyo/tinyexr> | BSD-3-Clause, with OpenEXR code under its BSD-3-Clause license |
| MikkTSpace, Blender's C++ port, `vendor/mikktspace/` | Blender v5.3.0 | `02f0899d78e374b63e7181d9061e1f7ab03419cc` | <https://projects.blender.org/blender/blender> (`intern/mikktspace/`) | Apache-2.0 |
| Vulkan Memory Allocator | v3.3.0 | `1d8f600fd424278486eade7ed3e877c99f0846b1` | <https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator> | MIT |
| volk | vulkan-sdk-1.4.363.0 | `54fc0d7a72887cbfc5b030d26897b2b40ac53fb8` | <https://github.com/zeux/volk> | MIT |
| Vulkan-Headers, C headers only | vulkan-sdk-1.4.363.0 | `6802bb4733b63ed5efd3adb308a6c885ef180ea1` | <https://github.com/KhronosGroup/Vulkan-Headers> | Apache-2.0 OR MIT |

## Update libraries

### Assimp

Assimp comes from its tagged source archive. Copy only the build and legal files
plus `cmake-modules/`, `code/`, `contrib/` and `include/` shown below. Do not copy
the root `.clang-format` or `test/models-nonbsd/`; the latter has separate licenses.

```bash
TAG=v6.0.6
ARCHIVE=/tmp/assimp-${TAG}.tar.gz
SOURCE=/tmp/assimp-${TAG}
curl -fL "https://github.com/assimp/assimp/archive/refs/tags/${TAG}.tar.gz" -o "$ARCHIVE"
sha256sum "$ARCHIVE"
mkdir "$SOURCE"
tar -xzf "$ARCHIVE" --strip-components=1 -C "$SOURCE"
rm -rf vendor/assimp
mkdir vendor/assimp
cp -a "$SOURCE"/{CMakeLists.txt,Build.md,CHANGES.md,CREDITS,LICENSE,Readme.md,SECURITY.md,assimp.pc.in} \
      "$SOURCE"/{cmake-modules,code,contrib,include} vendor/assimp/
rm -rf vendor/assimp/contrib/{android-cmake,draco,googletest,meshlab,tinyusdz,zip} \
       vendor/assimp/contrib/zlib/contrib
git ls-remote https://github.com/assimp/assimp.git "refs/tags/${TAG}"
```

Record the resolved tag commit and archive SHA-256. The v6.0.6 archive hash is
`5f7ed412b76575621df0525a762b31da5874afff352b3a890c6308db4ac7204c`.
Review the root and retained `contrib/` licenses, then update this table, the top-level
README and `THIRD_PARTY_NOTICES`. Search the sources of the enabled importers for copyright lines
that name others too, since Assimp's LICENSE leaves some out. Retained files must match upstream byte for byte, but for
three fixes to ordinary Blender and X3D files:

- `BlenderLoader.cpp` carries `804a00aec7b5f7ed9b633a804d97ce9e26faf6d6` from Assimp's master
  branch, for files with nested collections. Drop it with the first release that has it.
- `BlenderDNA.inl` casts cached objects with `dynamic_pointer_cast` in `ObjectCache::get`, for
  files with collection instances: the same collection was cached as a `Group` and then used as a
  `Collection`. Upstream has no fix yet, so check whether the cast is still static before an update.
- `X3DXmlHelper.cpp` reads a list of quoted strings in `getStringListAttribute`. Upstream joins
  `"a.png" "b.png"` into one name and refuses `"a.png"` alone, the two ways X3D files write a `url`.

Recheck every `ASSIMP_*` option because a rename can restore disabled code or dependencies.
Keep tools, samples, tests, Draco, USD and VRML disabled; they depend on pruned or downloaded sources.

Assimp builds as a static, import-only library. Exporters, tools, samples, tests,
documentation, installation, Draco, M3D, USD, VRML and C4D are disabled. OBJ, OFF,
PLY, STL, glTF and FBX remain native. A clean configure must report:

```text
Enabled:  AMF 3DS AC ASE ASSBIN B3D BVH COLLADA DXF CSM HMP IRRMESH IQM IRR LWO LWS
          MD2 MD3 MD5 MDC MDL NFF NDO OGRE OPENGEX MS3D COB BLEND IFC XGL
          Q3D Q3BSP RAW SIB SMD TERRAGEN 3D X X3D 3MF MMD
Disabled: OBJ OFF PLY FBX STL USD GLTF
```

Project code also uses two dependencies directly. The Assimp scans in `src/import/formats/`
read AMF, 3MF, Collada and X3D XML with the pugixml copy in `contrib/pugixml`, which CMake puts
on the include path, so it must survive the pruning above. The 3MF, AMF, IFCZIP
and ZAE scans inflate ZIP entries with `vendor/miniz`, not with Assimp's zlib.

Inspect the final link graph. Assimp and `zlibstatic` must come from `vendor/assimp/`,
with no system or downloaded dependency. Keep the zlib 1.2.13 Darwin workaround in the
root CMake file until upstream removes its `TARGET_OS_MAC` check.

### cgltf

```bash
# Example: update cgltf to v1.16
curl -sL https://raw.githubusercontent.com/jkuhlmann/cgltf/v1.16/cgltf.h -o vendor/cgltf/cgltf.h
curl -sL https://raw.githubusercontent.com/jkuhlmann/cgltf/v1.16/LICENSE  -o vendor/cgltf/LICENSE
git ls-remote https://github.com/jkuhlmann/cgltf refs/tags/v1.16
# Update both version tables and any changed license notice.
```

### stb_image

stb has no per-file tags. Use `master` and record the resolved HEAD SHA:

```bash
curl -sL https://raw.githubusercontent.com/nothings/stb/master/stb_image.h -o vendor/stb/stb_image.h
curl -sL https://raw.githubusercontent.com/nothings/stb/master/LICENSE      -o vendor/stb/LICENSE
git ls-remote https://github.com/nothings/stb HEAD
```

### miniz

miniz release assets contain the amalgamated `miniz.c` and `miniz.h` pair:

```bash
curl -sL https://github.com/richgel999/miniz/releases/download/<tag>/miniz-<tag>.zip -o /tmp/miniz.zip
unzip -o -j /tmp/miniz.zip miniz.c miniz.h LICENSE -d vendor/miniz
git ls-remote https://github.com/richgel999/miniz refs/tags/<tag>
```

Update both version tables and `THIRD_PARTY_NOTICES` if the license changed. Verify that
`MINIZ_NO_ZLIB_COMPATIBLE_NAMES`, `MINIZ_NO_STDIO` and `MINIZ_NO_ARCHIVE_APIS` still
exist upstream. A renamed or removed macro silently restores unwanted code. Never set
`MINIZ_NO_INFLATE_APIS`; tests use `mz_uncompress`.

### meshoptimizer

meshoptimizer is compiled through `meshoptimizer_impl.cpp`. `clang_cl_arm64/arm64_neon.h` is ours:
meshoptimizer includes a header of that name on Arm wherever `_MSC_VER` is defined, and clang-cl has
none.

```bash
BASE="https://raw.githubusercontent.com/zeux/meshoptimizer/<tag>"
curl -sL "$BASE/src/meshoptimizer.h" -o vendor/meshoptimizer/src/meshoptimizer.h
curl -sL "$BASE/LICENSE.md"          -o vendor/meshoptimizer/LICENSE.md
for f in allocator clusterizer indexanalyzer indexcodec indexgenerator \
          meshletcodec meshletutils opacitymap overdrawoptimizer partition \
          quantization rasterizer simplifier spatialorder stripifier \
          vcacheoptimizer vertexcodec vertexfilter vfetchoptimizer; do
    curl -sL "$BASE/src/$f.cpp" -o "vendor/meshoptimizer/src/$f.cpp"
done
git ls-remote https://github.com/zeux/meshoptimizer refs/tags/<tag>
# Update both version tables and any changed license notice.
```

### Draco

Draco is a decode-only glTF bitstream subset compiled through `draco_impl.cpp`.
Regenerate its source closure from upstream on every update:

```bash
TAG=<tag>; git clone --depth 1 --branch "$TAG" https://github.com/google/draco.git /tmp/draco && cd /tmp/draco
# 1. Build the decoder and generate draco_features.h.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDRACO_GLTF_BITSTREAM=ON -DDRACO_TESTS=OFF
cmake --build build --target draco_decoder -j

# 2. List decoder candidates, excluding encoders, I/O, scenes, tools and tests.
find src/draco -name '*.cc' \
  | grep -vE '_test\.cc$|/testing/|/tools/|/io/|/javascript/|/maya/|/unity/|/scene/|/texture/|/material/|/animation/' \
  | grep -viE 'encode|encoder|_enc' > /tmp/cand.txt

# 3. Archive the candidates and link a minimal DecodeMeshFromBuffer program. Read the
#    selected members from the link map, calculate their `c++ -M` header closure, and copy
#    both sets to vendor/draco/ without changing the src/draco/ layout.

# 4. Copy provenance files and the generated feature header.
cp LICENSE AUTHORS /path/to/vendor/draco/
cp build/draco/draco_features.h /path/to/vendor/draco/src/draco/draco_features.h   # then strip the "GENERATED" banner
git rev-parse HEAD   # record the commit SHA in the table above
```

Update both version tables. Verify that `vendor/draco/src/draco/draco_features.h` matches
`DRACO_GLTF_BITSTREAM=ON`, and update changed license notices.

### basis_universal and zstd

basis_universal provides the decode-only KTX2/Basis transcoder for `KHR_texture_basisu`.
Vendor its `transcoder/` directory and bundled zstd decode amalgam. `basisu_impl.cpp`
defines `BASISD_SUPPORT_KTX2`, `BASISD_SUPPORT_KTX2_ZSTD`, and
`BASISD_USE_UNALIGNED_WORD_READS=0`. The last setting avoids undefined unaligned reads
in the upstream x86 fast path. Leave GPU targets at their upstream defaults because
partial stripping does not compile. CMake applies `-w` to the shim and builds the zstd C
file through `rasterminal_c`.

```bash
TAG=<tag>; git clone --depth 1 --branch "$TAG" https://github.com/BinomialLLC/basis_universal.git /tmp/bu && cd /tmp/bu
cp transcoder/*           /path/to/vendor/basisu/transcoder/
cp zstd/zstd.h zstd/zstd_errors.h zstd/zstddeclib.c zstd/LICENSE  /path/to/vendor/basisu/zstd/
cp LICENSE                /path/to/vendor/basisu/LICENSE          # Apache-2.0 (basisu)
cp NOTICE                 /path/to/vendor/basisu/NOTICE           # required by Apache 2.0 4(d), do not drop
git rev-parse HEAD        # record the commit SHA in the table above (both basisu + zstd rows)
```

Verify that the `BASISD_SUPPORT_*` defines still compile and keep unaligned word reads
disabled. Update `THIRD_PARTY_NOTICES` when either the license or NOTICE changes; it
reproduces the NOTICE verbatim.

### libwebp

libwebp is a decode-only subset for `EXT_texture_webp`. Regenerate its source closure from
upstream on every update. `WEBP_DEC_SRCS` lists each C file because a unity build collides
on file-local statics. SIMD files select themselves through architecture macros and need no
per-file flags. `rasterminal_c` compiles them with `-w` and without LTO or C++ options.
Preserve the `src/` layout for repo-rooted internal includes.

```bash
TAG=v1.6.0; git clone --depth 1 --branch "$TAG" https://chromium.googlesource.com/webm/libwebp /tmp/webp && cd /tmp/webp

# 1. List libwebpdecoder's dec, dsp and utils groups, excluding MIPS and MSA.
CFILES=$(cat <<'EOF'
src/dec/alpha_dec.c src/dec/buffer_dec.c src/dec/frame_dec.c src/dec/idec_dec.c src/dec/io_dec.c src/dec/quant_dec.c src/dec/tree_dec.c src/dec/vp8_dec.c src/dec/vp8l_dec.c src/dec/webp_dec.c
src/dsp/alpha_processing.c src/dsp/cpu.c src/dsp/dec.c src/dsp/dec_clip_tables.c src/dsp/filters.c src/dsp/lossless.c src/dsp/rescaler.c src/dsp/upsampling.c src/dsp/yuv.c
src/dsp/alpha_processing_sse2.c src/dsp/dec_sse2.c src/dsp/filters_sse2.c src/dsp/lossless_sse2.c src/dsp/rescaler_sse2.c src/dsp/upsampling_sse2.c src/dsp/yuv_sse2.c
src/dsp/alpha_processing_sse41.c src/dsp/dec_sse41.c src/dsp/lossless_sse41.c src/dsp/upsampling_sse41.c src/dsp/yuv_sse41.c
src/dsp/lossless_avx2.c
src/dsp/alpha_processing_neon.c src/dsp/dec_neon.c src/dsp/filters_neon.c src/dsp/lossless_neon.c src/dsp/rescaler_neon.c src/dsp/upsampling_neon.c src/dsp/yuv_neon.c
src/utils/bit_reader_utils.c src/utils/color_cache_utils.c src/utils/filters_utils.c src/utils/huffman_utils.c src/utils/palette.c src/utils/quant_levels_dec_utils.c src/utils/rescaler_utils.c src/utils/random_utils.c src/utils/thread_utils.c src/utils/utils.c
EOF
)
# 2. Calculate the header closure. Native and portable x86 passes cover x86 SIMD. A third
#    pass forces WEBP_USE_NEON with a stub arm_neon.h so src/dsp/neon.h is included for ARM.
mkdir -p /tmp/armstub && : > /tmp/armstub/arm_neon.h
HDRS=$({ for m in "-march=native" ""; do for f in $CFILES; do gcc $m -DNDEBUG -I. -MM -MG $f 2>/dev/null; done; done
         for f in $CFILES; do gcc -DWEBP_USE_NEON -DNDEBUG -I. -isystem /tmp/armstub -MM -MG $f 2>/dev/null; done; } \
       | tr ' \\' '\n\n' | grep '^src/.*\.h$' | sed 's#/\./#/#' | sort -u)
# 3. Preserve the src/ layout and copy the license, patent grant and author list.
for f in $CFILES $HDRS; do mkdir -p /path/to/vendor/libwebp/$(dirname $f); cp $f /path/to/vendor/libwebp/$f; done
cp COPYING PATENTS AUTHORS /path/to/vendor/libwebp/
git rev-parse HEAD   # record the commit SHA in the table above
```

Keep `WEBP_DEC_SRCS` synchronized with the C closure. Update `THIRD_PARTY_NOTICES` when
the license or PATENTS changes.

### ufbx

ufbx is the `ufbx.c` and `ufbx.h` pair from a release tag. Record the peeled tag commit:

```bash
TAG=v0.25.0
for f in ufbx.c ufbx.h LICENSE; do
    curl -fsSL "https://raw.githubusercontent.com/ufbx/ufbx/${TAG}/$f" -o "vendor/ufbx/$f"
done
git ls-remote https://github.com/ufbx/ufbx.git "refs/tags/${TAG}^{}"
```

`ufbx.c` builds in `rasterminal_c`, whose flags omit fast math because upstream's animation
tests fail under `-ffast-math`. CMake sets `UFBX_UBSAN`, `UFBX_NO_FORMAT_OBJ`,
`UFBX_NO_SUBDIVISION`, `UFBX_NO_SCENE_EVALUATION` and `UFBX_NO_SKINNING_EVALUATION` on
`ufbx.c` only. Check that each macro still exists upstream, because ufbx ignores unknown
macros and a renamed one silently stops applying. `UFBX_UBSAN` keeps the undefined x86-64
shift out of release builds.

Run the upstream suite with the project's release flags before committing an update. It
needs the full feature set, so leave the `UFBX_NO_*` macros out. Every test must pass:

```bash
git clone --depth 1 --branch "$TAG" https://github.com/ufbx/ufbx.git /tmp/ufbx && cd /tmp/ufbx
cc -std=gnu11 -O2 -DUFBX_DEV -c test/runner.c -o runner.o
cc -std=c11 -O3 -funroll-loops -DNDEBUG -DUFBX_DEV -DUFBX_UBSAN -c ufbx.c -o ufbx.o
cc runner.o ufbx.o -lm -pthread -o runner && ./runner -d data
```

### jsmn

jsmn tokenizes the glTF JSON that cgltf does not parse. Upstream's last tag, v1.1.0, predates
its warning fixes, so the pin is a `master` commit:

```bash
COMMIT=$(git ls-remote https://github.com/zserge/jsmn.git HEAD | cut -f1)
for f in jsmn.h LICENSE; do
    curl -fsSL "https://raw.githubusercontent.com/zserge/jsmn/${COMMIT}/$f" -o "vendor/jsmn/$f"
done
echo "$COMMIT"
```

To pin an older commit, set `COMMIT` to it instead. Record the printed commit in the table.

Every translation unit that includes `jsmn.h` defines `JSMN_STATIC`, `JSMN_PARENT_LINKS` and
`JSMN_STRICT` first. cgltf's private copy sets the last two and declares its functions `static`
itself. Parent links let a closing bracket
find its opening token without scanning back over its siblings, and strict mode adds syntax
checks that the default mode skips. Strict mode still accepts some invalid JSON, such as `[1,]`. Such a unit must not also define
`CGLTF_IMPLEMENTATION`, because cgltf's copy declares the same names. jsmn stores offsets in
`int`, so callers reject input longer than `INT_MAX` bytes.

### bcdec

bcdec decodes BC1 to BC7 blocks for DDS textures. Upstream has no tags. The header states its
version, and the pin is a `main` commit:

```bash
COMMIT=$(git ls-remote https://github.com/iOrange/bcdec.git HEAD | cut -f1)
for f in bcdec.h LICENSE; do
    curl -fsSL "https://raw.githubusercontent.com/iOrange/bcdec/${COMMIT}/$f" -o "vendor/bcdec/$f"
done
echo "$COMMIT"
```

To pin an older commit, set `COMMIT` to it instead. Record the printed commit in the table.

`bcdec_impl.c` is project-owned and builds the implementation in `rasterminal_c`.
`BCDEC_BC4BC5_PRECISE` is a global define because it changes the BC4 and BC5 declarations,
and it adds signed-format support. CMake builds `bcdec_impl.c` with `-fsigned-char` because
the signed paths sign-extend through plain `char`. Check after an update that both still apply.

bcdec reads blocks as little-endian on any host. BC1, BC2 and BC3 store each RGBA pixel as one
host-order 32-bit word, so the destination must be 4-byte aligned with a pitch that is a
multiple of 4. On a big-endian host that store reverses the channel order, so callers swap
each BC1 pixel. BC2 and BC3 write alpha over the red byte there, so callers decode their color
half through the BC1 path and their alpha half on their own.

### Vulkan-Headers and volk

Both are pinned to the same Vulkan SDK tag, the newest one at least two weeks old that both
repositories carry. Only the C headers are vendored; `vulkan.hpp` and the C++ modules are not.

```bash
TAG=vulkan-sdk-1.4.363.0
for repo in KhronosGroup/Vulkan-Headers zeux/volk; do
    name=${repo#*/}
    curl -fL "https://github.com/${repo}/archive/refs/tags/${TAG}.tar.gz" -o "/tmp/${name}.tar.gz"
    sha256sum "/tmp/${name}.tar.gz"
    rm -rf "/tmp/${name}" && mkdir "/tmp/${name}"
    tar -xzf "/tmp/${name}.tar.gz" --strip-components=1 -C "/tmp/${name}"
    git ls-remote "https://github.com/${repo}" "refs/tags/${TAG}"
done
rm -rf vendor/vulkan-headers vendor/volk
mkdir -p vendor/vulkan-headers/include/{vulkan,vk_video} vendor/vulkan-headers/LICENSES vendor/volk
cp /tmp/Vulkan-Headers/include/vulkan/*.h vendor/vulkan-headers/include/vulkan/
cp /tmp/Vulkan-Headers/include/vk_video/*.h vendor/vulkan-headers/include/vk_video/
cp /tmp/Vulkan-Headers/LICENSE.md vendor/vulkan-headers/
cp /tmp/Vulkan-Headers/LICENSES/*.txt vendor/vulkan-headers/LICENSES/
cp /tmp/volk/{volk.h,volk.c,LICENSE.md} vendor/volk/
```

Archive SHA-256 at `vulkan-sdk-1.4.363.0`: Vulkan-Headers
`4a078be12bef21cfebc09d878b77a63cff9d68f899254a0b00d0e37ef73e7f7e`, volk
`1547d8d74395d4048fb3f4a6313da56db626e89b55db238d0d7e8944c8a645f3`.

### Vulkan Memory Allocator

```bash
TAG=v3.3.0
curl -fL "https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/archive/refs/tags/${TAG}.tar.gz" -o /tmp/vma.tar.gz
sha256sum /tmp/vma.tar.gz
rm -rf /tmp/vma && mkdir /tmp/vma && tar -xzf /tmp/vma.tar.gz --strip-components=1 -C /tmp/vma
cp /tmp/vma/include/vk_mem_alloc.h /tmp/vma/LICENSE.txt vendor/vma/
git ls-remote https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator "refs/tags/${TAG}"
```

Archive SHA-256 at `v3.3.0`: `c4f6bbe6b5a45c2eb610ca9d231158e313086d5b1a40c9922cb42b597419b14e`.

### MikkTSpace

The C++ port lives in Blender's `intern/mikktspace/`; the GitHub mirror serves the same tags. It
expects Blender to define `uint`, `LIKELY` and `UNLIKELY`, so the including source defines them
before the include. Check after an update that it still needs nothing else from Blender.

```bash
TAG=v5.3.0
for f in mikktspace.hh mikk_atomic_hash_set.hh mikk_float3.hh mikk_util.hh; do
    curl -fsSL "https://raw.githubusercontent.com/blender/blender/${TAG}/intern/mikktspace/$f" -o "vendor/mikktspace/$f"
done
curl -fsSL "https://raw.githubusercontent.com/blender/blender/${TAG}/doc/license/Apache2-license.txt" -o vendor/mikktspace/LICENSE
git ls-remote https://github.com/blender/blender "refs/tags/${TAG}"
```

### Highway

The CPU backend's vectors and the choice between its levels. The recipe takes the headers that
`highway.h` includes, without those of the targets `CMakeLists.txt` disables for having no fixed size
(SVE, RISC-V), and the three sources of the run-time dispatch. After an update:

- Set the version in `src/render/cpu/simd/begin.h`, which refuses any other copy on the include path.
- See whether `CMakeLists.txt` must name new targets in `HWY_DISABLED_TARGETS`, and add them to
  `tests/render/cpu/test_levels.cpp`.
- Compare the images of every level with those of the old version. An operation may keep its
  documented result and still change one the renderer relies on, such as which zero `Min` returns.

```bash
TAG=1.4.0
curl -fL "https://github.com/google/highway/archive/refs/tags/${TAG}.tar.gz" -o /tmp/highway.tar.gz
sha256sum /tmp/highway.tar.gz
rm -rf /tmp/highway && mkdir /tmp/highway && tar -xzf /tmp/highway.tar.gz --strip-components=1 -C /tmp/highway
rm -rf vendor/highway && mkdir -p vendor/highway/hwy/ops
cp /tmp/highway/LICENSE vendor/highway/
cp /tmp/highway/hwy/{abort,base,detect_compiler_arch,detect_targets,foreach_target,highway,highway_export}.h \
    /tmp/highway/hwy/{per_target,targets,x86_cpuid}.h /tmp/highway/hwy/{abort,per_target,targets}.cc vendor/highway/hwy/
for f in generic_ops inside set_macros shared scalar emu128 x86_128 x86_256 x86_512 x86_avx3 arm_neon ppc_vsx \
    loongarch_lsx loongarch_lasx wasm_128; do
    cp "/tmp/highway/hwy/ops/$f-inl.h" vendor/highway/hwy/ops/
done
git ls-remote https://github.com/google/highway "refs/tags/${TAG}" "refs/tags/${TAG}^{}"
```

Archive SHA-256 at `1.4.0`: `e72241ac9524bb653ae52ced768b508045d4438726a303f10181a38f764a453c`.

### tinyexr

Only the single-header library and the two headers it includes are vendored; the C library under
`src/` is not. `tinyexr_impl.cpp` is project-owned: it sets the configuration (ZIP through the
vendored miniz with `TINYEXR_USE_MINIZ`, no threads or OpenMP) and builds the implementation,
and CMake applies `-w` to it.

```bash
TAG=v3.4.0
curl -fL "https://github.com/syoyo/tinyexr/archive/refs/tags/${TAG}.tar.gz" -o /tmp/tinyexr.tar.gz
sha256sum /tmp/tinyexr.tar.gz
rm -rf /tmp/tinyexr && mkdir /tmp/tinyexr && tar -xzf /tmp/tinyexr.tar.gz --strip-components=1 -C /tmp/tinyexr
cp /tmp/tinyexr/{tinyexr.h,exr_reader.hh,streamreader.hh,LICENSE} vendor/tinyexr/
git ls-remote https://github.com/syoyo/tinyexr "refs/tags/${TAG}^{}"
```

Archive SHA-256 at `v3.4.0`: `1eed7356fcc8525d08b72deec4e8c1c822a2af888c8debc8094bc77000bd2481`.
