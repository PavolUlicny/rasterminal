# Architecture

## From file to image

1. A loader in `src/import/` reads the file into a `scene::Scene`.
2. `src/prep/` turns that into what the backends draw: meshes with normals and tangents, materials converted to one PBR model, mipmapped textures and the filtered environment.
3. `src/frame/` poses each frame. It plays animations, skins and morphs meshes on the CPU, and picks the lights that cast shadows.
4. A backend in `src/render/` draws the frame.
5. `src/output/` turns the image into kitty graphics, sixel, block characters or a PNG. `src/output/adapt/` picks the frame rate and the size of moving frames from how fast the terminal answers.

Both backends use a visibility buffer. They first find which triangle covers each pixel, then shade each pixel once. Transparent surfaces are sorted exactly, per pixel.

- The GPU backend has one renderer over a thin layer with a Vulkan and a Metal version. Its shaders are written in Slang and compiled into the binary. The driver compiles a frame's pipelines on threads of their own, and the viewer keeps drawing the old look until the new one's are done.
- The CPU backend bins triangles into tiles and shades them on every thread, eight pixels at a time, with [Highway](https://github.com/google/highway) SIMD.

## Modules

Each directory under `src/` is a module and its own library. A module may include only what `src/CMakeLists.txt` lists for it, and `tools/check_layers.py` checks that in CI.

| Module | Holds | Uses |
| --- | --- | --- |
| `math` | Vectors, matrices, bounds, camera math | |
| `platform` | Threads, files, terminal I/O, memory | |
| `simd` | The CPU levels and what per-level sources share (Highway) | |
| `scene` | The scene that loaders fill, and its validation | `math` |
| `import` | Format loaders, image decoders | `scene`, `platform`, `math` |
| `prep` | The prepared scene | `scene`, `platform`, `math` |
| `frame` | Animation, deformation, each frame's description | `prep`, `scene`, `platform`, `math` |
| `render` | `render::Backend`, the CPU and GPU backends, the shaders | `frame`, `prep`, `scene`, `platform`, `math`, `simd` |
| `terminal` | Terminal session, queries, input parsing, colors | `platform` |
| `output` | Terminal graphics and PNG files | `terminal`, `platform`, `simd`, `src/render/image.h` |
| `ui` | Text widths, HUD and help screen layout | `terminal` |
| `input` | Key bindings and actions | `terminal`, `platform` |
| `viewer` | Options, config file, viewer state | `ui`, `frame`, `prep`, `import`, `scene`, `platform`, `math` |
| `app_common` | What every front end needs: the scene on screen (`scene_view.h`), loading, recovery from a lost GPU, key bindings, messages | every module but `terminal` and `output`, and `src/output/png/png.h` |
| `app_terminal` | The interactive viewer in a terminal | `app_common` and every module above |
| `app_headless` | `--output` | `app_common`, `viewer`, `render` and below, `src/output/png/png.h` |
| `app_bench` | `--bench` | `app_common`, `app_terminal` and every module above |

The app modules are the folders of `src/app/`, and `src/app/main.cpp` picks one of them.

More rules that `check_layers.py` or review enforces:

- Only `src/platform/` includes OS headers or branches on the OS. Exceptions stay next to the code that needs them, such as a workaround for one library.
- Only `src/render/gpu/vulkan/` calls Vulkan, and only `src/render/gpu/metal/` calls Metal.
- The two backends include nothing from each other.
- `app_common` and `app_headless` reach no terminal header, not even through another module's header.
- `*_isa.cpp` files compile once per CPU level and may use Highway. `src/simd/begin.h` explains how to write such a file, and `src/simd/levels.h` picks the level. In the CPU backend they meet the rest at the structs in `data/` and the table in `kernels.h`.

## Where new code goes

| Adding | Where |
| --- | --- |
| A file format | A loader in `src/import/formats/` and a row in `src/import/registry.cpp`. Read binary data with `src/import/byte_reader.h`. |
| An option | The table in `src/viewer/options.cpp` and the `Option` enum in `options.h`. They feed `--help` and the config file. |
| A key | `src/input/default_bindings.h`, and `src/viewer/actions.h` for a new action |
| A terminal protocol | A presenter in `src/output/<protocol>/`, a value in `output::Protocol` and its name in `src/viewer/options.cpp` |
| A backend | A directory in `src/render/` that implements `render::Backend` |

List new files in `src/CMakeLists.txt` or `tests/CMakeLists.txt`.

The man page repeats the options and keys. When it no longer matches them, a unit test fails and writes a new page to copy over `man/rasterminal.1`.

## The two backends

The CPU and GPU backends have the same features. A rendering feature lands on both in one pull request, with a parity test that shows they agree.

Their images may differ only in edge coverage, texture filtering, floating-point precision and depth precision on nearly coplanar surfaces. Any other difference is a bug.

### Shared shading math

Formulas that both backends use are written once, in `src/render/shaders/shared/*.slang`. The files compile as Slang and as C++, so they use a small subset of both:

- The types are `real`, `real2`, `real3`, `real4`, `mask`, `ivec`, `uvec`, `sint` and `sreal`. Do not write `float`, `int`, `uint` or `bool`.
- Every function is `inline`. Float literals end in `f` and `uvec` literals in `u`.
- Read members one at a time, `.x` but not `.xy`. There are no matrices, so use three `dot` calls.
- Use `select(mask, a, b)` in place of `if` and `?:`. The only loop is a `for` over a `sint` with constant bounds.
- No `out` parameters, generics, textures, imports or namespaces.
- The available functions are `dot`, `cross`, `normalize`, `length`, `sqrt`, `rsqrt`, `exp`, `exp2`, `log2`, `pow`, `min`, `max`, `clamp`, `saturate`, `lerp`, `abs`, `sign`, `floor`, `frac`, `smoothstep`, `asuint` and `asfloat`.
- `uvec` takes `+`, `-`, `&`, `|`, constant shifts, comparisons and `select`. `min` and `max` take only `real`.

Add a new file to the include lists in `src/render/cpu/math/shared_math.h` and `src/render/shaders/shared_math_check.slang`. Give a new function a `SharedFn` value in `tests/render/cpu/probes.h`, a case in both switches of `probes_isa.cpp` and in `shared_math_check.slang`, and test cases in `tests/render/cpu/shared_math_cases.h`.

### Adding a rendering feature

1. Write its formulas in the shared math, with test cases.
2. Add the option and key. They reach both backends through `src/frame/look.h`.
3. Write the GPU half in `src/render/shaders/` and `src/render/gpu/`.
4. Write the CPU half in `src/render/cpu/`. Every CPU level must draw the same bytes. Check that with a build that has `-DRASTERMINAL_CPU_ALL_LEVELS=ON -DRASTERMINAL_PORTABLE=ON`.
5. Add unit tests, and a parity variant in `tools/parity.py` or a scene in `tests/scenes/manifest.txt`.
6. Run the [parity check](testing.md#parity) and add the new reference images.

### Adding a material layer

Clearcoat, sheen and similar features are layers on the base material. Each layer can have four hooks: surface, one per light, environment and result. Clearcoat has all four and is the one to copy. A layer needs:

- a `prep::Layer` value, a parameter block and a row in `prep::LAYERS`, in `src/prep/material.h`
- its values from the scene material, in `src/prep/material_conversion.cpp`
- a row for each of its factors and textures in the table of `src/scene/animation_target.cpp`, so that animations can change them. The row says which end of an animated range has the layer
- its formulas, in `src/render/shaders/shared/`
- its GPU hooks in `src/render/shaders/layers/`, its entries in `layers.slang` and its size and hooks in the tables of `src/render/gpu/scene_materials.cpp`
- its CPU hooks in `src/render/cpu/shade/layers.h`, its values in `src/render/cpu/data/materials.h` and their conversion in `src/render/cpu/scene/shade_inputs.cpp`
- a parity scene

The order in `prep::LAYERS` decides what covers what. A coat goes over everything before it, and the lightmap comes last.

- A layer that changes the base reflection, as anisotropy and iridescence do, needs only a surface hook.
- A layer that adds light keeps its own sum in `Sent`, and its result hook applies it.
- A CPU layer that few materials have joins `RARE_LAYERS`, so other materials do not pay for it.
- A layer with its own normal map also joins `normal_uvs` in `src/prep/materials.cpp` and the `MATERIAL_TANGENTS` test in `src/render/gpu/scene_materials.cpp`. One that needs tangents without a map follows `anisotropy_uvs`.
