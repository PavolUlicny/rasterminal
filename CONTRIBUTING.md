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

You need CMake 3.22 or newer, a C++20 compiler and a C compiler. GCC, Clang,
AppleClang and MSVC are supported. Third-party code is vendored under `vendor/`. See the README's
[build section](README.md#build) for other configurations and platforms.

### Test environment variables

The tests and the scripts under `tests/` and `tools/` set or read these. The
`RASTERMINAL_GPU_LOSE_AFTER*`, `RASTERMINAL_GPU_MEMORY_BUDGET` and `RASTERMINAL_GPU_POOL_LIMIT`
hooks reach paths a real GPU does not take on demand. Only `render::create_gpu_backend` reads
them, and a value it cannot parse makes the GPU backend unavailable, naming the variable and the
value.

| Variable | Effect |
| --- | --- |
| `RASTERMINAL_CPU_ISA=baseline` | The CPU backend runs its baseline kernels instead of the best level the CPU supports. |
| `RASTERMINAL_GPU_DEVICE=N` | The device the GPU tests use, as `--gpu` takes it. Default `0`. |
| `RASTERMINAL_REQUIRE_GPU=1` | GPU tests fail instead of skipping when no device is found. |
| `RASTERMINAL_GPU_LOSE_AFTER=N` | Each GPU backend renders N frames, then acts as if the device was lost: its next render, and every render, upload and pixel query after it, reports the loss. The device itself is not harmed. |
| `RASTERMINAL_GPU_LOSE_AFTER_UPLOADS=N` | As `RASTERMINAL_GPU_LOSE_AFTER`, but each GPU backend completes N scene uploads and acts lost from the next. |
| `RASTERMINAL_GPU_MEMORY_BUDGET=BYTES` | The GPU memory budget, in place of the driver's when smaller. Textures shrink to fit it. |
| `RASTERMINAL_GPU_POOL_LIMIT=BYTES` | Caps the GPU transparency pool, so frames with many transparent layers render in strips. |

### Code organization

Each directory under `src/` is a module, built as its own library by a `rasterminal_module()`
call in `CMakeLists.txt`. A module links only the modules its `USES` list names, and
`tools/check_layers.py` checks every project `#include` against the same lists, since a
header-only dependency links nothing. CI runs it.

| Module | Holds | Uses |
| --- | --- | --- |
| `math` | Vectors, matrices, projections, bounds, camera math | |
| `platform` | The OS interfaces: threads, files, terminal I/O, memory, shared memory | `math` |
| `scene` | The scene loaders fill, and its validation | `math` |
| `import` | Format loaders and image decoders into a `scene::Scene`, environment images | `scene`, `platform`, `math` |
| `prep` | The prepared scene the backends upload: geometry, materials, textures, environments | `scene`, `platform`, `math` |
| `frame` | The scene runtime: hierarchy, animation, deformation, each frame's description | `prep`, `scene`, `platform`, `math` |
| `render` | `render::Backend`, its CPU and GPU implementations and their shaders | `frame`, `prep`, `scene`, `platform`, `math` |
| `terminal` | The terminal session, its queries, input parsing, colors | `platform`, `math` |
| `output` | Presenters that turn an image into terminal graphics, and PNG files | `terminal`, `platform`, `math`, and `src/render/image.h` |
| `ui` | HUD and help screen layout in cells | `terminal`, `platform`, `math` |
| `input` | Key bindings, and input events mapped to actions | `terminal`, `platform`, `math` |
| `viewer` | Options, the config file, viewer state, HUD content, launch settings | `ui`, `terminal`, `frame`, `prep`, `import`, `scene`, `platform`, `math` |
| `app` | The executable, in `src/app/terminal/` | every module |

Within `render`, the CPU backend in `src/render/cpu/` and the GPU backend in `src/render/gpu/`
include nothing from each other, and only `src/render/gpu/vulkan/` sees the Vulkan API.

`CMakeLists.txt` lists files explicitly: add a source to its module's `SOURCES` and a test to
`rasterminal_tests`. Vendored C files go in the `rasterminal_c` library, built with C-only
flags and without LTO. New work goes here:

- A terminal graphics protocol: a presenter in `src/output/<protocol>/` that implements
  `output::Presenter` and states its `Traits`, and an `output::Protocol` value that
  `src/output/protocol.cpp` makes it for.
- A backend: a `render::Backend` in its own directory under `src/render/`, with its create
  function declared in `src/render/backend.h`.
- A shading layer: a `prep::Layer` value with its parameter block and row in
  `src/prep/material.h`, which lists the rest, and its hooks in both backends.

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
as the Windows lock around libwebp in `src/import/decode/webp.cpp`.

Headers use `.h`.

Loaders in `src/import/formats/` read a file into a `scene::Scene`, keeping what the format
stores even when the viewer cannot draw it yet. A new format adds a row to
`src/import/registry.cpp`; extensions no row claims go to Assimp. Read binary data with
`src/import/byte_reader.h`, which states each value's byte order, so loaders also work on
big-endian hosts.

Keep implementation details near the code and user-facing behavior in the README,
man page and CLI help.

## Code style

Check tracked Markdown files, including hidden directories, with:

```sh
git ls-files -z '*.md' ':!:vendor/*/**' | xargs -0 npx --yes markdownlint-cli@0.50.0
```

This excludes upstream documentation but includes the repository's `vendor/README.md`.
CI runs the same command in the `markdownlint` job.

Fix Markdown lint findings where practical. If a rule conflicts with intentional
formatting or document structure, use the narrowest exception and add a comment
explaining why it is needed. Prefer line- or file-specific exceptions over disabling
a rule repository-wide. For example, the changelog allows repeated section headings
under different releases.

Run `clang-format -i` on every C or C++ source and header you change under `src/`
or `tests/`, using clang-format 18 as CI does (`pip install clang-format==18.1.3`). Do not format `vendor/`. CI also runs clang-tidy, cppcheck, sanitizers and 32-bit builds.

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
