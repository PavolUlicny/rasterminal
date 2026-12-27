# Contributing to rasterminal

## Issues

Use the [issue forms](https://github.com/PavolUlicny/rasterminal/issues/new/choose). Include the
requested OS, terminal and version details with bug reports.

Before starting anything larger than a small fix, open a feature request to discuss the design or implementation.

## Building and testing

```sh
cmake -B build                            # configure
cmake --build build -j 8                  # build the viewer
cmake --build build --target check -j 8   # build and run the test suite
```

Give `-j` a job count. Without one, the Makefiles generator starts an unlimited number of
compiler processes.

The default build omits the test binary. Building the `check` target compiles it and runs
the suite.

You need CMake 3.22 or newer, a C++20 compiler and a C compiler. GCC, Clang, AppleClang,
clang-cl and MinGW-w64 are supported, so the code may use GNU attributes, builtins and vector
extensions everywhere. MSVC's `cl.exe` is not supported, and configuring with it fails.
Third-party code is vendored under `vendor/`. See the README's
[build section](README.md#build-from-source) for other configurations and platforms.

The GPU backend needs slangc at exactly the version `cmake/slang.cmake` pins, because the SPIR-V
it writes depends on the compiler version. Configure downloads that release into the build
directory unless it finds one on `PATH`, under `SLANG_DIR` or at `-DRASTERMINAL_SLANGC`; with many
build directories, one unpacked copy named by `SLANG_DIR` saves about 100 MB in each.
Configure with `-DRASTERMINAL_GPU=OFF` to build and test the CPU backend alone. A change
to the backends still has to pass with the GPU backend before it merges.

Every build with slangc also compiles each shader to MSL and checks its Metal binding table and
buffer layouts against the SPIR-V (`cmake/shader_tables.cmake`), so a shader change that breaks
Metal fails on every platform. Pass code names the generated `render::gpu::Shader` constants
(`shaders::post`), which carry the Metal data in macOS arm64 builds.

On macOS the GPU backend runs on Metal in arm64 builds only. An x86_64 build's GPU backend is
Vulkan alone, and a universal build with the GPU backend fails at configure. arm64 builds compile
the MSL to metallibs when configure finds Xcode's `metal` compiler working; Xcode 26 and later
install it as a separate component (`xcodebuild -downloadComponent MetalToolchain`). Without it
the build embeds the MSL, which the device compiles on first use, so the first start after a
shader change or a macOS update is slower. `-DRASTERMINAL_REQUIRE_METALLIB=ON`, which CI and
the release set, makes a missing compiler a configure error. Configure caches the result: after
installing or removing the compiler, `cmake -U RASTERMINAL_METALLIB build` clears it and
configures again.

The GPU tests skip when no GPU device is present. Mesa's lavapipe driver runs them on any
machine, and CI uses it: install it, point `VK_DRIVER_FILES` at its ICD file and set
`RASTERMINAL_REQUIRE_GPU=1` so a missing device fails instead of skipping. The Vulkan loader
ignores `VK_DRIVER_FILES` in an elevated Windows process; there, add the ICD file's path as a
`REG_DWORD` value of 0 under `HKLM\SOFTWARE\Khronos\Vulkan\Drivers`, as CI does. Install the Khronos
validation layer too and enable it with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`; the GPU
tests fail on any message it sends. CI also sets `VK_KHRONOS_VALIDATION_VALIDATE_SYNC=true` for
its synchronization checks. Under ASan, pass `LSAN_OPTIONS=suppressions=tests/lsan-vulkan.supp`
(an absolute path): the process keeps its Vulkan instance until exit, so the layer's state is
still allocated then.

Vulkan devices without dynamic rendering, such as NVIDIA Kepler and AMD GCN 1 to 3 on their last
drivers, record raster passes in classic render passes and framebuffers. So does Intel's Windows
driver, whose dynamic rendering crashes. Devices without geometry shaders or 32-bit draw indices,
such as Mali on PanVK, draw triangles non-indexed and read their indices in the vertex shader, and
devices without multi-draw indirect make one draw call per indirect record. Run the GPU tests a
second time with `RASTERMINAL_GPU_VULKAN_FALLBACKS=1` to take all of these paths on any Vulkan
device; CI does on lavapipe.

On a Mac with Apple silicon the GPU tests run on the Metal device, first in the device list.
Metal has no message callback: its validation layers read the environment when the first device
is created, and the tests fail only when a layer aborts the process. Set `MTL_DEBUG_LAYER=1` and
`MTL_DEBUG_LAYER_ERROR_MODE=assert` for API validation, and `MTL_SHADER_VALIDATION=1`,
`MTL_SHADER_VALIDATION_TEXTURE_USAGE=1`, `MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1` and
`MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1` for shader validation. The texture usage check is the
one that reports a texture a shader read without the device making it resident. On macOS 15 and
later the device keeps every resource in a residency set, so run the tests a second time with
`RASTERMINAL_GPU_METAL_RESIDENCY=fallback` to cover the path older systems take. CI runs API
validation alone: the hosted runners' GPU is paravirtual, has no residency sets or timestamps, and
its shader validation reports every bindless texture read as a usage mismatch. To run the tests
on Vulkan on a Mac, install a Vulkan loader and KosmicKrisp, point `VK_DRIVER_FILES` at
KosmicKrisp's ICD file and set `RASTERMINAL_GPU_DEVICE=vulkan`, or set
`RASTERMINAL_GPU_HIDE_METAL=1` so the list holds Vulkan devices alone, as on other systems.

Metal also tracks hazards on the paravirtual device, which renders some frames wrong without it,
so CI catches no missing fence wait. On an M5 the tests catch a missing wait between compute or
blit passes, which hangs the GPU or leaves stale words, but not one before a render pass or
between the encoders of one pass: the M5 starts neither before the earlier work ends, fence or
not. A change to the fences in `src/render/gpu/metal/passes.mm` needs a careful read against the
pass declarations as well as a run on Apple silicon.

Sanitizer builds take their flags from `CFLAGS`, `CXXFLAGS` and `LDFLAGS` at configure time, as
CI's sanitizer jobs pass them. On macOS arm64, put them in `OBJCXXFLAGS` too: CMake compiles the
Metal layer as Objective-C++, which reads neither the C nor the C++ flags.

Editors running clangd need no compilation database: clangd reads `compile_flags.txt` and
`.clangd`. The embedded shaders and assets are headers the build generates, which clangd finds in
`build/generated/` once `build/` has been built, or after
`cmake --build build --target rasterminal_generated` alone. A `build/compile_commands.json`
(`CMAKE_EXPORT_COMPILE_COMMANDS`) replaces `compile_flags.txt` for clangd, so keep it current or
leave it out.

### Test environment variables

The tests and the scripts under `tests/` and `tools/` set or read these. The
`RASTERMINAL_GPU_LOSE_AFTER*`, `RASTERMINAL_GPU_MEMORY_BUDGET` and `RASTERMINAL_GPU_POOL_LIMIT`
hooks reach paths a real GPU does not take on demand. Only `render::create_gpu_backend` reads
them, and a value it cannot parse makes the GPU backend unavailable, naming the variable and the
value. The device hooks, `RASTERMINAL_GPU_HIDE_METAL`, `RASTERMINAL_GPU_METAL_RESIDENCY` and
`RASTERMINAL_GPU_VULKAN_FALLBACKS`, apply wherever a GPU device is chosen: every
`create_gpu_backend` overload and the tests' own devices read them and reject a value they cannot
take in the same way.

| Variable | Effect |
| --- | --- |
| `RASTERMINAL_CPU_ISA=LEVEL` | The CPU backend runs this level instead of the best one the CPU supports: a name `--bench` prints, such as `SSE4`, or `baseline` for the lowest with vectors. `plain` is the level without, in builds that have it. |
| `RASTERMINAL_GPU_DEVICE=N` | The device the GPU tests use, as `--gpu` takes it. Default `0`. |
| `RASTERMINAL_REQUIRE_GPU=1` | GPU tests fail instead of skipping when no device is found. |
| `RASTERMINAL_GPU_LOSE_AFTER=N` | Each GPU backend renders N frames, then acts as if the device was lost: its next render, and every render, upload and pixel query after it, reports the loss. The device itself is not harmed. |
| `RASTERMINAL_GPU_LOSE_AFTER_UPLOADS=N` | As `RASTERMINAL_GPU_LOSE_AFTER`, but each GPU backend completes N scene uploads and acts lost from the next. |
| `RASTERMINAL_GPU_MEMORY_BUDGET=BYTES` | The GPU memory budget, in place of the driver's when smaller. Material textures and environment backgrounds shrink to fit it. |
| `RASTERMINAL_GPU_POOL_LIMIT=BYTES` | Caps the GPU transparency pool, so frames with many transparent layers render in strips. |
| `RASTERMINAL_GPU_HIDE_METAL=1` | No Metal device is listed, so on a Mac too `VK_DRIVER_FILES` decides which devices the tests see. |
| `RASTERMINAL_GPU_METAL_RESIDENCY=fallback` | The Metal device uses no residency set and makes each encoder's textures resident itself, as on systems without residency sets. |
| `RASTERMINAL_GPU_VULKAN_FALLBACKS=1` | The Vulkan device takes the paths of devices without dynamic rendering, geometry shaders, 32-bit draw indices or multi-draw indirect. It leaves those features disabled, so validation reports any use of them. |
| `RASTERMINAL_LOCAL_MODELS=DIR` | Where `tools/fetch_scenes.py` and `tools/parity.py` find the manifest's `local` scenes. Without it those scenes are left out. |

### Code organization

Each directory under `src/` is a module, built as its own library by a `rasterminal_module()`
call in `src/CMakeLists.txt`. A module links only the modules its `USES` list names, and
`tools/check_layers.py` checks every project `#include` against the same lists, since a
header-only dependency links nothing. CI runs it.

| Module | Holds | Uses |
| --- | --- | --- |
| `math` | Vectors, matrices, projections, bounds, camera math | |
| `platform` | The OS interfaces: threads, files, terminal I/O, memory, shared memory | |
| `scene` | The scene loaders fill, and its validation | `math` |
| `import` | Format loaders and image decoders into a `scene::Scene`, environment images | `scene`, `platform`, `math` |
| `prep` | The prepared scene the backends upload: geometry, materials, textures, environments | `scene`, `platform`, `math` |
| `frame` | The scene runtime: hierarchy, animation, deformation, each frame's description | `prep`, `scene`, `platform`, `math` |
| `render` | `render::Backend`, its CPU and GPU implementations and their shaders | `frame`, `prep`, `scene`, `platform`, `math` |
| `terminal` | The terminal session, its queries, input parsing, colors | `platform` |
| `output` | Presenters that turn an image into terminal graphics, and PNG files | `terminal`, `platform`, and `src/render/image.h` |
| `ui` | HUD and help screen layout in cells | `terminal` |
| `input` | Key bindings, and input events mapped to actions | `terminal`, `platform` |
| `viewer` | Options, the config file, viewer state, HUD content, launch settings | `ui`, `terminal`, `frame`, `prep`, `import`, `scene`, `platform`, `math` |
| `app` | The executable, in `src/app/terminal/` | every module |

Within `render`, the CPU backend in `src/render/cpu/` and the GPU backend in `src/render/gpu/`
include nothing from each other. Only `src/render/gpu/vulkan/` sees the Vulkan API, and only
`src/render/gpu/metal/` sees Metal and Apple's other frameworks; `tools/check_layers.py` checks
both. The rest of the GPU backend reaches either API through `src/render/gpu/layer.h`, apart from
device selection, which lists and creates devices through each API's `create.h`.

The CPU backend is two programs. Host code in `scene/`, `front/` and `frame/` compiles once: it
converts the scene, bins triangles and runs the passes. Region code compiles once per CPU level. It
is one folder per pass (`setup/`, `raster/`, `shade/`, `ao/`, `transparency/`, `post/`) over the
shared `simd/`, `math/`, `texture/` and `geometry/`. The two meet only at the plain structs in
`data/` and the kernel table in `kernels.h`. No pass includes another. `CPU_FOLDERS` in
`tools/check_layers.py` states what each folder may include, and `src/render/cpu/simd/begin.h` how
region headers work.

`src/CMakeLists.txt` and `tests/CMakeLists.txt` list files explicitly: add a source to its module's `SOURCES` and a test to
`rasterminal_tests`. Vendored C files go in the `rasterminal_c` library, built with C-only
flags and without LTO. New work goes here:

- A terminal graphics protocol: a presenter in `src/output/<protocol>/` that implements
  `output::Presenter` and states its `Traits`, and an `output::Protocol` value that
  `src/output/protocol.cpp` makes it for.
- A backend: a `render::Backend` in its own directory under `src/render/`, with its create
  function declared in `src/render/backend.h`.
- A rendering feature or a material layer: both backends at once, as
  [the two backends](#the-two-backends) describes.

Includes in `src/` and `tests/` are root-relative, such as
`#include "src/render/backend.h"` and `#include "tests/foo.h"`. Do not use `../` paths or
bare neighboring filenames. Put test sources under `tests/<module>/`; shared helpers
and fixtures stay at `tests/` root.

In `src/`, only `src/platform/` includes OS headers (`<windows.h>`, `<unistd.h>`,
`<termios.h>`, `<sys/...>`) or branches on the target OS. Other code calls the interfaces in
`src/platform/`; tests may branch on the OS. Compiler- and CPU-specific code, such as intrinsics, diagnostic
pragmas and inlining attributes, stays next to the code that uses it. So do C library
extensions that differ by platform, such as the locale-aware number parsers in
`src/import/numbers.cpp`, and workarounds for a vendored library's platform gaps, such
as the Windows lock around libwebp in `src/import/decode/webp.cpp`. Graphics API code that exists
for one OS stays in that API's directory, such as the Metal layer and the Vulkan loader search on
macOS. The app's `main` branches on macOS arm64 too, to set Metal's validation variables before
any thread starts.

Headers use `.h`.

Loaders in `src/import/formats/` read a file into a `scene::Scene`, keeping what the format
stores even when the viewer cannot draw it yet. A new format adds a row to
`src/import/registry.cpp`; extensions no row claims go to Assimp. Read binary data with
`src/import/byte_reader.h`, which states each value's byte order.

Options live in one table in `src/viewer/options.cpp`, which gives each option its flag, its
config-file key and its `--help` text. Key bindings live in `src/input/default_bindings.h`, by
action name. A new option or key goes there and nowhere else.

Keep implementation details near the code and user-facing behavior in the README,
man page and CLI help.

## The two backends

### Lockstep

The CPU backend in `src/render/cpu/` and the GPU backend in `src/render/gpu/` have the same
features. A rendering feature lands on both in the same pull request, with a parity test that
shows they agree, or it does not land. Neither backend is a fallback with fewer features.

The images may differ only where the arithmetic is allowed to: coverage of pixels on triangle
edges, texture filtering precision and the implementation-defined anisotropic filter, half-float
storage on the GPU against float on the CPU, floating-point contraction and transcendental
precision, and depth precision on nearly coplanar surfaces. Anything else is a bug in one of
them.

### Shared shading math

Every formula both backends use lives once, in `src/render/shaders/shared/*.slang`, written in a
subset that compiles both as Slang and as C++. The GPU shaders include these files directly, and
the CPU backend includes them through `src/render/cpu/math/shared_math.h` inside each ISA
level's namespace, once with scalar types and once with SIMD types. The subset:

- Types are the aliases `real`, `real2`, `real3`, `real4`, `mask`, `ivec`, `uvec`, `sint` and
  `sreal`, which each including side defines. `float`, `int`, `uint`, `bool` and the other
  built-in type names do not appear.
- Every function is `inline`. Floating literals carry the `f` suffix.
- Members are read one at a time by name (`.x`, not `.xy`). No matrices: a 3x3 product is three
  `dot` calls with named row constants.
- No `if`, `?:`, `while`, `switch` or jumps. A choice is `select(mask, a, b)`, and a loop is a
  `for` over a `sint` counter with constant bounds.
- No `inout` or `out` parameters, generics, textures, imports or namespaces, and no standard
  functions beyond `dot`, `cross`, `normalize`, `length`, `sqrt`, `rsqrt`, `exp`, `exp2`, `log2`,
  `pow`, `min`, `max`, `clamp`, `saturate`, `lerp`, `abs`, `sign`, `floor`, `frac`,
  `smoothstep`, and the bit casts `asuint` and `asfloat` between `real` and `uvec`.
- Integer work is on `uvec`, with `+`, `-`, `&`, `|`, shifts by constants, comparisons and
  `select`, and literals with the `u` suffix. `min` and `max` take `real` only.

`tools/check_shared_math.py` enforces the subset, and CI runs it. A new file goes in the include
lists of `src/render/cpu/math/shared_math.h` and `src/render/shaders/shared_math_check.slang`; a
new function gets a `render::cpu::SharedFn` value and cases in
`tests/render/cpu/shared_math_cases.h`, which check the scalar, wide and GPU results against
each other within a stated absolute and relative bound.

A constant both backends use lives in one header, never in two places.

### Adding a rendering feature

1. Put its formulas in the shared math, with their test cases.
2. Add its option to the options table and its key, if any, to the bindings. The viewer turns
   them into the look in `src/frame/look.h`, which both backends read.
3. Implement the GPU half: the shaders in `src/render/shaders/` and the host code in
   `src/render/gpu/`. Only `src/render/gpu/vulkan/` calls Vulkan and only
   `src/render/gpu/metal/` calls Metal; the passes record through `src/render/gpu/layer.h`, so
   they run on both.
4. Implement the CPU half in `src/render/cpu/`. Hot loops go in the `*_isa.cpp` files, which
   compile once per CPU level (SSE2, SSE4 and AVX2 on x86, NEON on arm64). Every level must draw
   the same bytes. Test that with `-DRASTERMINAL_CPU_ALL_LEVELS=ON` and `-DRASTERMINAL_PORTABLE=ON`,
   which add a level of plain arrays that stops the program when a conversion or a gather gets a
   value whose result differs between CPUs. In optimized builds the test suite runs
   `tools/check_isa_objects.py`, which fails when raised code leaks out of its level, and
   `tools/check_simd_codegen.py`; CI also runs `tools/check_vectorized.py`, which fails when
   a hot function stops vectorizing.
5. Add unit tests for each backend under `tests/render/`, and a parity variant in the
   `VARIANTS` table of `tools/parity.py` or a scene in `tests/scenes/manifest.txt`.
6. Run the parity check on both backends and add the new reference images.

### Adding a material layer

Material features beyond the base PBR model, such as clearcoat or sheen, are layers. Each
material record carries a mask of its layers and an offset into a per-scene table of their
parameter blocks, and shading runs each present layer's hooks in the order of `prep::Layer`: a
surface hook before lighting, a lobe hook per punctual light, an image hook for the environment's
light, and a result hook on the lit color. Clearcoat has all four and is the example to follow. A
layer is:

- a `prep::Layer` value, its parameter block, and its row in `prep::LAYERS` in
  `src/prep/material.h`, in hook order;
- its resolution from the scene material in `src/prep/materials.cpp`;
- its formulas in `src/render/shaders/shared/`;
- its GPU hooks in `src/render/shaders/layers/`, with a line in `layers.slang`;
- its CPU hooks and row in `src/render/cpu/shade/layers.h`, its texture slots, their
  kinds and its values in `src/render/cpu/data/materials.h`, and its block conversion in
  `src/render/cpu/scene/shade_inputs.cpp`;
- a parity scene that uses it.

Static checks on both sides compare their tables with `prep::LAYERS`. Pick the place in the order by
what the result hook must cover: a coat goes over everything before it, and the lightmap comes last
to darken the coat's reflections too. A layer that adds light over the rest keeps its own sum next
to the coat's in `Sent`, in `shade.slang` and in `src/render/cpu/shade/layers.h`, and its result
hook puts that over the color. Light from behind the surface, as diffuse transmission lets it
through, has such a sum too. A layer that changes the base's specular lobe or its reflectance, as
anisotropy and iridescence do, needs only a surface hook: it writes the changed values into
`Surface` (`LayerState` on the CPU), and all lighting reads them from there. On the CPU, a layer
that few materials have joins `RARE_LAYERS`, which keeps it out of the programs of the others.
Preparation drops a layer whose values change nothing. A layer with its own normal map also joins
`normal_uvs` in `src/prep/materials.cpp`, which builds its tangents, and the test for
`MATERIAL_TANGENTS` in `src/render/gpu/scene_materials.cpp`. A layer that needs tangents without a
normal map follows `anisotropy_uvs` there, and keeps them where textures are off.

### Parity and reference images

`tools/parity.py` renders every scene and variant in `tests/scenes/manifest.txt` on the CPU
backend and on each GPU you name, and compares the images with `rasterminal_compare`, which
builds with the tests. It measures the CIE76 color difference per pixel and checks its mean, its
99th percentile and the share of pixels above 20. CPU against GPU must stay within mean 0.2,
99th percentile 2.0 and 0.03% of pixels. The CPU image is also compared with the committed
reference in `tests/reference/`, within mean 0.3, 99th percentile 3.0 and 0.05%, which catches a
change both backends make together.

```sh
python3 tools/fetch_scenes.py --set ci
python3 tools/parity.py --rasterminal build/rasterminal --compare build/rasterminal_compare \
  --set ci --backends cpu,gpu:0 --out parity
```

`tools/fetch_scenes.py` downloads the Khronos sample models at the commit the manifest pins and
checks their SHA-256. The report goes to `parity/report.md`, with difference images under
`parity/diff`. CI runs the `ci` set on lavapipe.

The references are the CPU backend's images at the AVX2 level. `tools/update_references.sh
BUILD_DIR` renders them again from a portable Release build on an AVX2 machine, refuses any other
build, replaces the images that are missing or fail the reference limits (all of them with
`--force`) and prints `git status` for them. Look at every changed
image before committing it: a reference update says the image was meant to change.

A scene or variant that cannot have a reference yet goes in `tests/reference/pending.txt`,
with the work that completes it. A pending scene still runs parity; a pending variant does not
render. The run fails when a pending entry has a reference, so the change that adds the
reference also removes the entry.

## Code style

Check tracked Markdown files, including hidden directories, with:

```sh
git ls-files -z '*.md' ':!:vendor/*/**' | xargs -0 npx --yes markdownlint-cli@0.50.0
```

This excludes upstream documentation but includes the repository's `vendor/README.md`.
CI runs the same command in the `source checks` job.

Fix Markdown lint findings where practical. If a rule conflicts with intentional
formatting or document structure, use the narrowest exception and add a comment
explaining why it is needed. Prefer line- or file-specific exceptions over disabling
a rule repository-wide. For example, the changelog allows repeated section headings
under different releases.

Run `clang-format -i` on every C++ or Objective-C++ source and header you change under `src/`
or `tests/`, using clang-format 18 as CI does (`pip install clang-format==18.1.3`). Format only `.cpp`, `.h` and `.mm`
files, not `vendor/`, Slang shaders or scripts. CI also runs clang-tidy, cppcheck,
sanitizers, 32-bit builds, `tools/check_layers.py` and `tools/check_shared_math.py`.

## Pull requests

Open pull requests against `main`. All CI jobs must pass before merge.

## Commits and changelog

Use a one-line conventional commit message, such as
`fix(stl): reject truncated binary headers`. Add user-visible changes to `CHANGELOG.md`
under `## [Unreleased]`.

## Vendored libraries

Do not edit vendored sources by hand. Refresh libraries from upstream using the
[vendor update instructions](vendor/README.md). Record version, source, configuration
and license changes in that file and in `THIRD_PARTY_NOTICES`.

## License

By contributing, you agree to license your contributions under the project's
[MIT license](LICENSE).
