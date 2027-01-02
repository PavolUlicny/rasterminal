# Vendored libraries

Each library is vendored as a header, source subset or full tree according to the
project's needs. Every file in a library's directory is upstream's, byte for byte. Never edit one,
and leave upstream's bugs to upstream. The files we write to compile and configure the libraries are in
`vendor/glue/`. `vendor/.clang-format` disables formatting and `.gitattributes` suppresses the
libraries' diffs.

Run the commands below from the repository root unless a recipe changes directory.
Run the update recipes in Bash. They rely on brace expansion and word splitting
of unquoted variables. Replace placeholder tags and destination paths before
running a recipe.

After any update, remove the old `build` directory, then rebuild and test:

```bash
rm -rf build
cmake -B build
cmake --build build --target check -j 8
```

| Library | Version | Commit | Upstream | License |
| --- | --- | --- | --- | --- |
| Assimp | v6.0.6 | `a79ff6bbce54d3e01186a918dc6374ed55317426` | <https://github.com/assimp/assimp> | BSD-3-Clause plus bundled-component licenses |
| stb_image | v2.30 | `31c1ad37456438565541f4919958214b6e762fb4` | <https://github.com/nothings/stb> | MIT / Unlicense, dual-licensed |
| cgltf | master, post-v1.15 | `85cd62382dfea638278962690cf515023f33ed00` | <https://github.com/jkuhlmann/cgltf> | MIT |
| meshoptimizer | v1.3 | `9e1f07b159d3cb777f1c67ed31fc11fd117986f4` | <https://github.com/zeux/meshoptimizer> | MIT |
| draco | 1.5.9 | `554628821c3448319d7d4ae48db170b8c63e1aaf` | <https://github.com/google/draco> | Apache-2.0 |
| basis_universal, `vendor/basisu/` | v3.0.0 | `f04076625d4405b1c46fe248c0779aaff6acb2e9` | <https://github.com/BinomialLLC/basis_universal> | Apache-2.0 |
| zstd decode amalgamation | bundled with basis_universal `v3.0.0` | `f04076625d4405b1c46fe248c0779aaff6acb2e9` | <https://github.com/BinomialLLC/basis_universal> with a vendored copy of <https://github.com/facebook/zstd> | BSD-3-Clause |
| libwebp decode subset, `vendor/libwebp/` | v1.6.0 | `4fa21912338357f89e4fd51cf2368325b59e9bd9` | <https://chromium.googlesource.com/webm/libwebp> | BSD-3-Clause + PATENTS |
| miniz release amalgamation | 3.1.2 | `77d0dce8627735138c51770d1799a1ef48f2117d` | <https://github.com/richgel999/miniz> | MIT |
| ufbx | v0.25.0 | `29903ab594e6c569e41ec1bf683aff23a5356116` | <https://github.com/ufbx/ufbx> | MIT / Unlicense, dual-licensed |
| jsmn | master, post-v1.1.0 | `25647e692c7906b96ffd2b05ca54c097948e879c` | <https://github.com/zserge/jsmn> | MIT |
| bcdec | v0.985, untagged | `80859ed3b7afb1c527a2a99d70c61457bea72d0c` | <https://github.com/iOrange/bcdec> | MIT / Unlicense, dual-licensed |
| Highway, dispatch and operations only, `vendor/highway/` | 1.4.0 | `2607d3b5b0113992fe84d3848859eae13b3b52c1` | <https://github.com/google/highway> | Apache-2.0 OR BSD-3-Clause |
| tinyexr, the C files that read | v3.5.0 | `b9502408878645e830583a87380bd2a3851438f6` | <https://github.com/syoyo/tinyexr> | BSD-3-Clause, with code under BSD-3-Clause (OpenEXR), Apache-2.0 (fpnge, LLVM) and the Unlicense (fpng) |
| MikkTSpace, Blender's C++ port, `vendor/mikktspace/` | Blender v5.3.0 | `02f0899d78e374b63e7181d9061e1f7ab03419cc` | <https://projects.blender.org/blender/blender> (`intern/mikktspace/`) | Apache-2.0 |
| Vulkan Memory Allocator | v3.5.0 | `0f1a757da579831283413295cc7f3b47eb521c77` | <https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator> | MIT |
| volk | vulkan-sdk-1.4.370.0 | `14a0f437cd0991f7615044b0664d2fc297e95363` | <https://github.com/zeux/volk> | MIT |
| Vulkan-Headers, C headers only | vulkan-sdk-1.4.370.0 | `ca4ece43971296ea761ab4d80425b2bdc142db71` | <https://github.com/KhronosGroup/Vulkan-Headers> | Apache-2.0 OR MIT |

## Verify a library

To check vendored files against upstream, unpack GitHub's archive of the pinned commit,
`https://github.com/<owner>/<repository>/archive/<commit>.tar.gz`, and compare. These are the
archives' SHA-256 hashes. MikkTSpace has none, since its archive is all of Blender.

| Library | SHA-256 |
| --- | --- |
| Assimp | `01da797267a6ab00ddde591564cd88382b32a9d7f29bb6222ed88929bc363964` |
| stb | `e4e3bba9c572a4a4148373a914d88ea0f0d11de8cc2c66739926e7eca0223319` |
| cgltf | `793aba47e4bbe7a1a4c5822313e0b187c07cdb0a610d1ff65dcbd0619e90a65b` |
| meshoptimizer | `e753b45fbc410031bd69cb278180ae31fa0d5430d0c3e662e3a3b100467ce0b3` |
| draco | `a0805527f2c2f983e409a2b353d115606d30084177252f61241d4d5239213900` |
| basis_universal with zstd | `364cce1265207f6050c6cf8caa050421d6966833a39c177142aaf1dcf99254a0` |
| libwebp, from the GitHub mirror `webmproject/libwebp` | `923f3382a47a2af185c3240c954cf004428b237bd7317413a95146d01eb4b94b` |
| miniz, release file `miniz-3.1.2.zip` | `f0446d863f9c19926ad9483c523fdc42e42b8d4a6a431d27e09d49c79a140d9a` |
| ufbx | `3bd821aa1014d3683ebedf9e311ed80888a5db02d3fd3606931709be15c0baa8` |
| jsmn | `02ac62537ea34ee33b55efa41a832b78086548715298a454b6f304e29a7c9d43` |
| bcdec | `c54b589fd1db768994c8bb4bbe9dbd658fb9401ce56cb7a1c544cb1ca2c0a033` |
| Highway | `741d705781e0b3e406beda8f1f994fbae01321237ce8023a1ad90fbaf7940c25` |
| tinyexr | `2b4f9bfcadfc0b7a2e497eeb30c145eeed6ff61e1cab26908de73843ea8f00f3` |
| Vulkan Memory Allocator | `5e72cb8b7f788cb5c9ae8195936fcbb3f4e9a0b14cdf9abb05e472891e9098cf` |
| volk | `3648030e4b0cf1cef924b1101ff76a5dc8954483ddc918fc1e3995a57b5485fd` |
| Vulkan-Headers | `f8824478c88810ab1430de1a603874158fdcf45ab9784dc4d0c30b693ccede13` |

## Update libraries

Record the new commit in the first table and the new archive's hash in the second, and update
`THIRD_PARTY_NOTICES` if a license or a notice changed.

### Assimp

Assimp comes from its tagged source archive. Copy only the build and legal files
plus `cmake-modules/`, `code/`, `contrib/` and `include/` shown below. Do not copy
the root `.clang-format` or `test/models-nonbsd/`; the latter has separate licenses.

```bash
TAG=v6.0.6
ARCHIVE=/tmp/assimp-${TAG}.tar.gz
SOURCE=/tmp/assimp-${TAG}
curl -fL "https://github.com/assimp/assimp/archive/refs/tags/${TAG}.tar.gz" -o "$ARCHIVE"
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

Review the root and retained `contrib/` licenses, then update the tables above and
`THIRD_PARTY_NOTICES`. Search the sources of the enabled importers for copyright lines
that name others too, since Assimp's LICENSE leaves some out.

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
with no system or downloaded dependency. Keep the zlib 1.2.13 Darwin workaround in
`cmake/vendor.cmake` until upstream removes its `TARGET_OS_MAC` check.

### cgltf

The pin is a `master` commit. Record the printed commit in the table:

```bash
COMMIT=$(git ls-remote https://github.com/jkuhlmann/cgltf.git HEAD | cut -f1)
for f in cgltf.h LICENSE; do
    curl -fsSL "https://raw.githubusercontent.com/jkuhlmann/cgltf/${COMMIT}/$f" -o "vendor/cgltf/$f"
done
echo "$COMMIT"
```

### stb_image

stb has no per-file tags, so the pin is a `master` commit. Record the printed commit in the table:

```bash
COMMIT=$(git ls-remote https://github.com/nothings/stb.git HEAD | cut -f1)
for f in stb_image.h LICENSE; do
    curl -fsSL "https://raw.githubusercontent.com/nothings/stb/${COMMIT}/$f" -o "vendor/stb/$f"
done
echo "$COMMIT"
```

### miniz

miniz release assets contain the amalgamated `miniz.c` and `miniz.h` pair:

```bash
curl -fsSL https://github.com/richgel999/miniz/releases/download/<tag>/miniz-<tag>.zip -o /tmp/miniz.zip
unzip -o -j /tmp/miniz.zip miniz.c miniz.h LICENSE -d vendor/miniz
git ls-remote https://github.com/richgel999/miniz refs/tags/<tag>
```

Verify that
`MINIZ_NO_ZLIB_COMPATIBLE_NAMES`, `MINIZ_NO_STDIO` and `MINIZ_NO_ARCHIVE_APIS` still
exist upstream. A renamed or removed macro silently restores unwanted code. Never set
`MINIZ_NO_INFLATE_APIS`; tests use `mz_uncompress`.

### meshoptimizer

meshoptimizer is compiled through `glue/meshoptimizer_impl.cpp`. `glue/clang_cl_arm64/arm64_neon.h` is ours:
meshoptimizer includes a header of that name on Arm wherever `_MSC_VER` is defined, and clang-cl has
none.

```bash
BASE="https://raw.githubusercontent.com/zeux/meshoptimizer/<tag>"
curl -fsSL "$BASE/src/meshoptimizer.h" -o vendor/meshoptimizer/src/meshoptimizer.h
curl -fsSL "$BASE/LICENSE.md"          -o vendor/meshoptimizer/LICENSE.md
for f in allocator clusterizer indexanalyzer indexcodec indexgenerator \
          meshletcodec meshletutils opacitymap overdrawoptimizer partition \
          quantization rasterizer remesher simplifier spatialorder stripifier \
          tangentspace vcacheoptimizer vertexcodec vertexfilter vfetchoptimizer; do
    curl -fsSL "$BASE/src/$f.cpp" -o "vendor/meshoptimizer/src/$f.cpp"
done
git ls-remote https://github.com/zeux/meshoptimizer refs/tags/<tag>
```

### Draco

Draco is a decode-only glTF bitstream subset compiled through `glue/draco_impl.cpp`.
Regenerate its source closure from upstream on every update:

```bash
TAG=<tag>; git clone --depth 1 --branch "$TAG" https://github.com/google/draco.git /tmp/draco && cd /tmp/draco
# 1. Build the decoder and generate draco_features.h.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDRACO_GLTF_BITSTREAM=ON -DDRACO_TESTS=OFF
cmake --build build --target draco_decoder -j 8

# 2. List decoder candidates, excluding encoders, I/O, scenes, tools and tests.
find src/draco -name '*.cc' \
  | grep -vE '_test\.cc$|/testing/|/tools/|/io/|/javascript/|/maya/|/unity/|/scene/|/texture/|/material/|/animation/' \
  | grep -viE 'encode|encoder|_enc' > /tmp/cand.txt

# 3. Archive the candidates and link a minimal DecodeMeshFromBuffer program. Read the
#    selected members from the link map, calculate their `c++ -M` header closure, and copy
#    both sets to vendor/draco/ without changing the src/draco/ layout.

# 4. Copy provenance files and compare the generated feature header.
cp LICENSE AUTHORS /path/to/vendor/draco/
grep define build/draco/draco_features.h   # must match vendor/glue/draco/draco_features.h
git rev-parse HEAD   # record the commit SHA in the table above
```

### basis_universal and zstd

basis_universal provides the decode-only KTX2/Basis transcoder for `KHR_texture_basisu`.
Vendor its `transcoder/` directory and bundled zstd decode amalgam. `glue/basisu_impl.cpp`
enables KTX2 and Zstd, and turns off the writers of GPU block formats because rasterminal only
transcodes to RGBA. Those switches do not affect which files can be read. CMake applies `-w` to
the shim and builds the zstd C file through `rasterminal_c`.

```bash
TAG=<tag>; git clone --depth 1 --branch "$TAG" https://github.com/BinomialLLC/basis_universal.git /tmp/bu && cd /tmp/bu
cp transcoder/*           /path/to/vendor/basisu/transcoder/
cp zstd/zstd.h zstd/zstd_errors.h zstd/zstddeclib.c zstd/LICENSE  /path/to/vendor/basisu/zstd/
cp LICENSE                /path/to/vendor/basisu/LICENSE          # Apache-2.0 (basisu)
cp NOTICE                 /path/to/vendor/basisu/NOTICE           # required by Apache 2.0 4(d), do not drop
git rev-parse HEAD        # record the commit SHA in the table above (both basisu + zstd rows)
```

Compare the `BASISD_SUPPORT_*` defines with the switches in `basisu_transcoder.cpp`, since an
unknown one is ignored without a message. basis_universal requires IEEE arithmetic. Its headers
refuse fast math, and `basisu_transcoder_init()` prints a banner to stderr when it finds other
unsafe flags, so `src/CMakeLists.txt` compiles both files that include them without. Decode a
KTX2 file and check that stderr stays empty. Update `THIRD_PARTY_NOTICES` when either the license
or NOTICE changes; it reproduces the NOTICE verbatim.

### libwebp

libwebp is a decode-only subset for `EXT_texture_webp`. Regenerate its source closure from
upstream on every update. `WEBP_DEC_SRCS` lists each C file because a unity build collides
on file-local statics. SIMD files select themselves through architecture macros. Only
clang-cl on x86 needs per-file flags, which `cmake/vendor.cmake` sets for the SSE4.1 and AVX2
files. Keep `WEBP_USE_THREAD`, which makes the lazy initialization thread-safe on POSIX.
`rasterminal_c` compiles the files with `-w` and without LTO or C++ options. Preserve the `src/` layout for repo-rooted internal includes.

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

`glue/bcdec_impl.c` builds the implementation in `rasterminal_c`.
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
TAG=vulkan-sdk-1.4.370.0
for repo in KhronosGroup/Vulkan-Headers zeux/volk; do
    name=${repo#*/}
    curl -fL "https://github.com/${repo}/archive/refs/tags/${TAG}.tar.gz" -o "/tmp/${name}.tar.gz"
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

### Vulkan Memory Allocator

```bash
TAG=v3.5.0
curl -fL "https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/archive/refs/tags/${TAG}.tar.gz" -o /tmp/vma.tar.gz
rm -rf /tmp/vma && mkdir /tmp/vma && tar -xzf /tmp/vma.tar.gz --strip-components=1 -C /tmp/vma
cp /tmp/vma/include/vk_mem_alloc.h /tmp/vma/LICENSE.txt vendor/vma/
git ls-remote https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator "refs/tags/${TAG}"
```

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
`highway.h` includes, without those of the targets `cmake/cpu_levels.cmake` disables for having no fixed size
(SVE, RISC-V), and the three sources of the run-time dispatch. After an update:

- Set the version in `src/render/cpu/simd/begin.h`, which refuses any other copy on the include path.
- See whether `cmake/cpu_levels.cmake` must name new targets in `HWY_DISABLED_TARGETS`, and add them to
  `tests/render/cpu/test_levels.cpp`.
- Compare the images of every level with those of the old version. An operation may keep its
  documented result and still change one the renderer relies on, such as which zero `Min` returns.

```bash
TAG=1.4.0
curl -fL "https://github.com/google/highway/archive/refs/tags/${TAG}.tar.gz" -o /tmp/highway.tar.gz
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

### tinyexr

Only the files that reading needs are vendored. The writer, the GPU and spectral code, HTJ2K and
Zstandard stay out, and `cmake/vendor.cmake` lists the sources and turns the last two off. Upstream's
HTJ2K code comes from OpenJPH, whose license its `NOTICE` does not list.

The inflate in 3.5.0 writes past its output buffer on some damaged ZIP and PXR24 data. Upstream has
rewritten it since, so take the next release. Link errors after an update name files to add.

```bash
TAG=v3.5.0
curl -fL "https://github.com/syoyo/tinyexr/archive/refs/tags/${TAG}.tar.gz" -o /tmp/tinyexr.tar.gz
rm -rf /tmp/tinyexr && mkdir /tmp/tinyexr && tar -xzf /tmp/tinyexr.tar.gz --strip-components=1 -C /tmp/tinyexr
rm -rf vendor/tinyexr && mkdir -p vendor/tinyexr/{include,src,deps/math}
cp /tmp/tinyexr/{LICENSE,NOTICE} vendor/tinyexr/
cp /tmp/tinyexr/include/exr.h vendor/tinyexr/include/
cp /tmp/tinyexr/deps/math/*.h vendor/tinyexr/deps/math/
for f in attr b44 codec color context convert core cpu deep deflate fpnge half math piz pxr24 reader \
    reader_api resize rle simd_neon simd_table simd_x86 source source_part thread util_simd_neon \
    util_simd_x86 zip; do
    cp "/tmp/tinyexr/src/exr_$f.c" vendor/tinyexr/src/
done
for f in exr_internal exr_jph_plan exr_jph_profile exr_jph_readers exr_jph_scalar exr_jph_workspace \
    exr_out_buf exr_safec_helpers exr_safec_part exr_simd_x86_targets exr_string \
    exr_util_x86_targets safec; do
    cp "/tmp/tinyexr/src/$f.h" vendor/tinyexr/src/
done
git ls-remote https://github.com/syoyo/tinyexr "refs/tags/${TAG}" "refs/tags/${TAG}^{}"
```
