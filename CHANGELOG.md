# Changelog

<!-- markdownlint-configure-file {"MD024": {"siblings_only": true}} -->

User-visible changes to rasterminal.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
Release versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

This release replaces the renderer. rasterminal now draws with a GPU backend on Vulkan and Metal, or with a CPU backend that has the same features on machines without a usable GPU. Both shade physically based materials lit by a built-in studio environment, and both use the lights, cameras and animation stored in the file. The two backends draw the same image, apart from small differences in edge coverage, texture filtering and floating-point precision. Most options and keys changed, and the old names were removed without aliases. The Removed section maps each old option to its replacement.

### Added

#### Rendering

- A GPU backend on Vulkan 1.2 and, on Macs with Apple silicon, on Metal, with shaders written in Slang and compiled into the binary. rasterminal loads Vulkan at run time, so the same binary starts on machines without a Vulkan loader. On Vulkan the backend needs descriptor indexing, so Raspberry Pi 4 and 5, PowerVR, Mali Bifrost GPUs such as the G52, and Intel Ivy Bridge to Broadwell GPUs on Linux use the CPU backend. Drivers without geometry shaders, such as Mesa's PanVK on the Mali-G57, G610 and G720, also run it, with more vertex work on dense meshes. Drivers without dynamic rendering, such as the last ones for NVIDIA Kepler and AMD GCN 1 to 3, run it through classic render passes. On Metal it needs Apple silicon and macOS 13.3 or newer; Intel Macs may run it on Vulkan through MoltenVK, untested on their GPUs.
- A CPU backend that rasterizes in tiles on every thread and shades eight pixels at a time. Release builds carry SSE2, SSE4 and AVX2 code on x86 and NEON code on arm64, and pick the best one the CPU runs. Builds for Power, LoongArch and IBM Z use the vector instructions of those CPUs.
- `--backend auto|gpu|cpu` chooses the backend. `auto`, the default, uses the first hardware GPU and falls back to the CPU backend with a note that says why. `--gpu` picks a device by index into one list of every API's devices, Metal's first, by part of its name, or by API with `metal` or `vulkan`. Software Vulkan devices such as lavapipe run only when `--gpu` selects them.
- When the GPU device is lost, rasterminal reloads the scene on a new device. After a second loss, or when no new device comes up, it continues on the CPU backend. Textures that do not fit the GPU's memory budget shrink to fit, with a note.
- Physically based shading for glTF metallic-roughness and specular-glossiness materials, with normal, occlusion and emissive maps, `KHR_materials_emissive_strength`, `KHR_materials_ior` and unlit materials. Phong materials from OBJ, FBX and Assimp formats are converted to the same model. Lightmaps that Assimp formats such as Collada store multiply the lit surface.
- Image-based lighting. The default environment is the Studio Kontrast 04 HDRI from Poly Haven, built into the binary. `--environment auto`, the default, lights a glTF file that has `EXT_lights_image_based` with its own environment and everything else with the built-in one. `default` always takes the built-in one, `none` turns it off, and a path loads an equirectangular image in any format `--formats` lists. `--environment-intensity` and `--environment-rotation` adjust it.
- The file's own point, spot and directional lights, from glTF `KHR_lights_punctual`, FBX and Assimp formats. `--no-scene-lights` ignores them. `--headlight` lights from the camera, and turns on by itself with `--environment none` when the file has no lights of its own.
- `--shadows` casts shadows from up to four of the file's lights, or from the brightest region of the environment when the file has no lights. `--ground` adds a ground plane under the model that catches shadows and ambient occlusion.
- `--ao` turns on screen-space ambient occlusion (GTAO).
- `--tone-mapping khronos-neutral|agx|aces|none` and `--exposure`. The default is Khronos PBR Neutral.
- `--style pbr|solid|unlit|wireframe`. Solid ignores textures and lights the model with a fixed studio rig or a matcap (`--solid-lighting`), in the material's base color, a neutral gray or a random color per node (`--solid-color`).
- `--inspect base-color|normals|uv-checker` shows a surface property instead of the lit image.
- `--flat-shading`, `--edges` over any style with `--edge-color`, `--backface-highlight` and `--no-textures`.
- Points and lines draw, as round discs or shaded spheres (`--point-shape`, `--point-size`) and lines of `--line-width` pixels.
- Blended materials sort exactly per pixel on both backends, with additive and multiply blending.
- Clear coats from glTF `KHR_materials_clearcoat`, FBX and MTL: a second glossy layer over the material, such as car paint or varnish, with its own roughness. glTF and FBX coats can have their own normal map, and FBX coats keep their color and index of refraction.
- `KHR_materials_specular`: the strength and the color of a non-metal's reflections, on glass too. FBX materials that state them use it as well.
- Sheen from glTF `KHR_materials_sheen`, FBX and MTL: the soft light that cloth such as velvet reflects at grazing angles.
- Iridescence from glTF `KHR_materials_iridescence` and the thin film of FBX materials: reflections whose color changes with the angle, as on soap bubbles and oil.
- Anisotropy from glTF `KHR_materials_anisotropy`, FBX and MTL: brushed metal and other surfaces with a grain stretch lights and the environment into streaks. Meshes without tangents get them built along their UVs, and a mesh with neither keeps round reflections, with a note.
- Glass from glTF `KHR_materials_transmission` and `KHR_materials_volume` and from FBX transmission. It lets the scene behind it through, tinted by its color and by its volume's attenuation over the distance the light travels inside. Glass with a volume refracts what lies behind it, and rough glass blurs it, in screen space as the Khronos glTF Sample Viewer does. Lights behind glass shine through it. The Solid and Unlit styles show glass unrefracted.
- Dispersion from glTF `KHR_materials_dispersion`: glass with a volume splits what lies behind it into the colors of the rainbow, as a prism does.
- Diffuse transmission from glTF `KHR_materials_diffuse_transmission`: light from behind shines through leaves, paper and lampshades, tinted by its own color and by a volume's attenuation. It keeps doing so with `--shadows`, for thin sheets and for closed objects.
- Diffuse roughness from FBX materials: matte surfaces such as clay and plaster look flatter than smooth ones under the same light.
- `--background gradient|color|environment` and `--background-color`, which takes one color or two for a gradient. The environment shows at its image's own resolution, or at a smaller one with a note where the GPU's memory or largest texture size requires it. An 8K image takes 180 MB of memory. `--transparent-background` leaves the background transparent in PNG output and kitty graphics.
- `--supersample auto|N` renders at N times the output size, from 1 to 4, and averages it down, which smooths edges and fine texture detail. `auto`, the default, is the largest factor whose samples per frame fit the budget measured for this output and backend, so it follows the window size: at 1280x720 it is 1 for kitty and sixel on the CPU backend and 4 on a GPU. Software Vulkan devices use the CPU budgets, and PNG output uses 4. When a factor would pass the backend's size limit or memory budget, also after a terminal resize, rasterminal uses the largest one that fits and says so.
- `--fxaa` smooths edges with FXAA after the downsample. It is off by default: measured against 256 samples per pixel, it blurred more texture detail than it smoothed edges in most test scenes.
- Mipmapped textures with anisotropic filtering up to 8x. `--max-anisotropy` lowers the limit.

#### Viewer

- Standard views with `--view` and the `1`, `3`, `7` and `9` keys, orthographic projection with `--projection` and `5`, `--fov`, and an exact camera with `--camera-position`, `--camera-target` and `--camera-up`.
- The file's cameras: `--camera` and `C` and `Shift+C` switch between them and the free camera.
- Panning with Shift and the arrow keys or a right or middle drag, zooming toward the cursor with the wheel, orbiting with horizontal scrolling, a double-click that moves the pivot to the surface under the cursor, and `F` to frame the whole scene.
- `--up` sets the scene's up axis, and `U` switches between +Y and +Z.
- Animation for glTF, FBX and Assimp formats, with skinning, morph targets and the node transforms and morph weights of `KHR_animation_pointer`. `--animation`, `--play`, `--animation-speed` and `--animation-time` set it up; `Space` plays, `,` and `.` step, `{` and `}` choose the animation, and `<` and `>` change the speed. Animated files open paused in their own pose.
- Material variants from `KHR_materials_variants`, chosen with `--variant` or `V` and `Shift+V`.
- Several files, or a directory of them, open in one session; `[` and `]` or Page Up and Page Down switch between them. Files load in the background.
- `--watch`, on by default, reloads a file when it changes on disk. `Ctrl+R` reloads it now.
- `Ctrl+P` saves a screenshot, rendered offscreen without the HUD at `--screenshot-size`, to `--screenshot-file`.
- `Tab` switches first-person mode on and off.
- A config file, `rasterminal/config` in the platform's config directory, takes `key = value` lines for options and `key.<action> = <key>` lines that rebind keys. `--config` reads another file and `--no-config` ignores it.
- A new HUD bar that shows the style, the active toggles and state the image cannot show, such as the animation time or the scene camera. `?` opens a help screen that lists every key, `H` hides the HUD, and `P` or `--show-fps` shows the frame rate. The file name goes to the window title.
- A progress line on stderr, when it is a terminal, while a file loads.
- `--info` prints a report of each file's nodes, meshes, materials, animations, cameras and lights. `--formats` lists the supported formats.

#### Output

- `--output PATH` renders a PNG headless and exits; `-` writes it to stdout, and `--size` sets its size. A name with `{frame}` renders an animation as an image sequence at `--output-fps`. Names take the templates `{model}`, `{n}`, `{frame}`, `{frame:4}` and `{date}`.
- `--sixel-colors auto|N|MIN-MAX` sets the sixel palette size. A range lets each scene take a size within it; `auto`, the default, is 24 to 64 colors.
- `--bench-graphics kitty|sixel|blocks` makes `--bench` also encode each frame for that protocol and report the encode time and bytes per frame. Kitty uses direct transport, the path a remote session takes.
- `--bench-json` prints the bench report as JSON on stdout, and `--gpu-validation` runs the GPU backend under the Khronos validation layer on Vulkan, or under Metal's API and shader validation.

#### Loading

- A native FBX loader built on ufbx replaces Assimp's FBX importer. More files open, including FBX 6 ASCII files, and FBX files load about three times faster. Hidden nodes are not drawn, faces marked as holes are left out, and LOD groups draw their most detailed level.
- A native OFF loader replaces Assimp's OFF importer. Face colors, texture coordinates, point clouds without faces and faces with many corners draw, and vertex colors after normals have the right values. Comments between the vertices or faces of a file made rasterminal hang or refuse it.
- KTX2, WebP and DDS textures load in every model format, chosen by file content rather than extension. DDS support covers 2D textures with BC1 to BC7 block compression or uncompressed formats.
- glTF files draw `EXT_mesh_gpu_instancing` instances, `KHR_materials_pbrSpecularGlossiness` materials and `MSFT_texture_dds` textures, hide nodes that `KHR_node_visibility` marks hidden, and draw the most detailed `MSFT_lod` level.
- Normal maps without stored tangents get MikkTSpace tangents, the convention most bakers use.
- OBJ materials use the PBR `Pr`, `Pm`, `map_Pr` and `map_Pm` statements.
- Binary STL files with facet colors in the VisCAM/SolidView or Materialise Magics convention draw in those colors.
- PLY faces stored as triangle strips load. A PLY file with several MeshLab `TextureFile` comments textures each face from the file its `texnumber` names; only the first texture was used before.

#### Platforms

- Release binaries for Linux arm64 and for Intel Macs, next to Linux x86_64, macOS arm64 and Windows x86_64. The Intel Mac binary renders on the CPU, or through MoltenVK where it is installed.

### Changed

- Models draw with physically based shading under the studio environment, Khronos PBR Neutral tone mapping and a gradient background. They used Blinn-Phong lighting on black.
- `--ao` is screen-space ambient occlusion and is off by default. It was occlusion baked per vertex and on by default.
- `--cull` culls back faces only of single-sided materials, as glTF specifies. OBJ, STL and most Assimp formats do not state sidedness, so their back faces draw. `K` cycles back faces through culled, shown and highlighted.
- `--yaw` and `--pitch` take any angle and `--zoom` any factor above 0. All three apply after `--view`.
- `--bench N` needs its frame count, renders at 1920x1080 by default, and reports the median, 95th percentile and maximum of each stage: update, render, readback, encode and write. `--bench` renders at supersampling factor 1 without FXAA unless `--supersample`, `--fxaa` or `--bench-graphics` is given; with `--bench-graphics` it uses that protocol's defaults.
- `-j` and `--threads` need a count, from 1 to 1024.
- The frame rate shows in the HUD only when asked for, with `P` or `--show-fps`.
- `R` resets the camera to its launch state. It used to reset every setting.
- On Linux and macOS the viewer opens the controlling terminal itself, so it runs with stdin or stdout redirected, and `TERM=dumb` gets 256 colors instead of an error. Without a controlling terminal it exits with an error.
- Most keys changed. The full list is in `--help`, the `?` screen and `man rasterminal`:
  - `M` and `Shift+M` cycle the styles; `1`, `2` and `3` no longer pick a shading mode.
  - `O` toggles spinning; `Space` plays and pauses animation.
  - The arrow keys orbit; `W`, `A`, `S` and `D` move only in first-person mode.
  - `L` toggles the headlight, `C` switches cameras, `B` cycles the background fill and `S` toggles shadows.
- On x86, the release binary chooses between SSE2, SSE4 and AVX2 code at run time.
- Building needs a C++20 compiler and, for the GPU backend, slangc 2026.22.1. `-DRASTERMINAL_GPU=OFF` builds without the GPU backend and without slangc, and 32-bit builds always do.
- On Windows, building needs clang-cl, a component of Visual Studio, or MinGW-w64. MSVC's own compiler, `cl.exe`, no longer builds rasterminal. The Windows release binary is built with clang-cl.
- Linux release binaries run on glibc 2.28 and newer, as on RHEL 8, Debian 10 and Ubuntu 20.04. They needed the glibc of the machine that built them, a recent Ubuntu.
- OBJ files load faster, because rasterminal now reads them with its own parser on every thread. An 850 MB OBJ file loads in 2.9 seconds instead of 8.1 on a 16-thread laptop.
- Formats read through Assimp load about 1.6 times faster. rasterminal now computes their missing normals itself, so `--smooth-angle 180` is fully smooth instead of capped at Assimp's 175 degrees.
- In every format, a texture missing from its stored path is also looked for by file name in the model's directory, and both lookups ignore letter case. A note names the file used.
- glTF normal maps use the tangents the file stores, where it stores them, instead of tangents derived from the texture coordinates.
- Malformed files fail with an error instead of loading partially. Examples are PLY faces with out-of-range indices, which were skipped, and glTF primitives with a gap in their `TEXCOORD_n` sets.
- A glTF file whose `extensionsRequired` lists an extension rasterminal does not read fails to load.
- PLY headers are limited to 1 MB, with lines up to 64 KB.
- rasterminal prints a `note:` line for each texture it cannot find or decode, and a load that fails while importing or preparing the model prints its reason before the summary line.
- KTX2 cube maps and texture arrays with more than one layer no longer load as textures. rasterminal used their first face or layer.
- Sixel images use a palette fitted to each frame instead of the fixed 240-color xterm palette. Colors are much closer to the rendered image, especially in dark and muted scenes, and only the palette's registers are sent. Muted, detailed scenes can produce larger frames, which reach xterm's default `maxStringParse` limit at smaller windows.
- The startup query asks for the terminal's sixel color register count, and the palette never uses more registers than the terminal reports.
- Release builds no longer disable the compiler's stack-buffer and stack-clash protections.
- On Windows, texture names inside model files are read as UTF-8, as current exporters write them. A non-ASCII texture name that an older tool saved in the system's ANSI code page no longer opens.

### Removed

Removed options are unknown-option errors. Where a replacement exists:

| Removed | Use instead |
| --- | --- |
| `--shading wireframe`, `-s wireframe` | `--style wireframe` |
| `--shading flat`, `-s flat` | `--flat-shading` |
| `--shading phong`, `-s phong` | `--style pbr`, the default |
| `--bg COLOR`, `-b COLOR` | `--background color --background-color '#rrggbb'` |
| `--lighting`, `-l` | No direct replacement: light comes from `--environment`, the file's lights and `--headlight` |
| `--wireframe-color`, `-w` | `--edge-color '#rrggbb'` |
| `--texture`, `--no-texture` | `--textures`, `--no-textures` |
| `--fps N`, `-f N` | `--max-fps N` |
| bare `--fps`, bare `-f` | `--max-fps none` |
| `-S` | `--spin` |
| `-B N` | `--bench N` |
| bare `--bench`, bare `-B` | `--bench 200` |
| bare `-j`, bare `--threads` | Leave it out: the default is the hardware thread count |
| `--color 24bit` | `--color truecolor` |

- The lighting modes, the six wireframe colors and the black, gray and white background presets, with their keys.

### Fixed

- Lights in FBX and Collada files that Blender 2.80 or newer exported light a scene as the same scene's glTF export does. rasterminal converts their watts to photometric units and applies the file's unit to their falloff.
- A Collada spot light without an FCOLLADA or OpenCOLLADA outer angle ends at its falloff angle. It lit past 90 degrees.
- On Windows, text that rasterminal prints to the console, such as model and mesh names with accents or Japanese characters, shows correctly. It was garbled unless the console already used UTF-8.
- Concave polygons in OBJ and PLY files no longer cover area outside the polygon, also in large faces and in faces whose holes join the outline through zero-width bridges, as Maya writes them. PLY polygons were split into fans, and OBJ polygons were wrong in some concave cases.
- OBJ and MTL lines that end in a backslash continue on the next line, as the format defines. A face or texture statement split this way used to fail to load or name the wrong file.
- AC3D models load upright. They were turned as if they were Z-up, and an object with both a position and a rotation turned about its parent's origin instead of its own.
- Collada materials that older exporters marked with a transparency of 0 to mean opaque no longer load invisible.
- X3D `TextureTransform` nodes apply to their textures, shapes with `solid="false"` draw both sides, and shininess uses X3D's scale. Box, Cone, Cylinder, Sphere and face-set geometry without texture coordinates gets X3D's default mapping, and a shape without an `Appearance` draws unlit in white.
- In formats read through Assimp, such as LightWave, NFF and X3D, textures mapped by a sphere or cylinder projection no longer smear across the seam. Box projections used to leave the texture coordinates unset, and a projection over a flat model failed the load.
- PLY files with face colors keep their authored vertex normals and the face colors' alpha. The normals were replaced with computed ones, and the alpha was dropped.
- PLY files that mix face sizes load. They failed before.
- PLY files whose header lines end in a carriage return alone or are indented load. They failed before.
- AMF files in a zip archive, as slicers write them, load.
- X3D files find textures and `Inline` files whose `url` is a quoted string or a list of them, as nearly all exporters write it. Such files failed to load or lost their textures.
- Blender files with nested collections no longer crash rasterminal.
- Collada, 3MF, AMF and X3D files whose nodes contain themselves, nest deeper than 2048 levels or multiply into more than 524288 copies fail with an error, also when X3D `Inline` nodes do it across files. They crashed rasterminal or filled the memory.
- Binary PGM and PPM textures with 16-bit samples, or with a maxval below the format's maximum, decode correctly. 16-bit samples were read in the wrong byte order, and a lower maxval was not scaled up.
- 3MF colors are read as sRGB, as the format defines, and 3MF textures apply their `wrap`, `mirror` and `clamp` tile styles.
- On POSIX, quitting while the terminal or SSH link has stopped reading output no longer leaves the terminal on the alternate screen with the cursor hidden and mouse tracking or synchronized output still on. Exit discards the unsent frame and waits up to a second for each cleanup write.
- On Windows with long paths enabled, models and the files they reference open from paths of 260 characters or longer, such as deep OneDrive folders or nested extracted archives.
- On Windows consoles that reject writes to the input queue, Ctrl+C no longer occasionally waits for a keypress before quitting.
- On macOS, `man rasterminal` no longer warns that the page is not compatible with mandoc.
- In a classic Windows console with QuickEdit on, clicking the window while a model loads no longer leaves the viewer blank until Esc is pressed. The viewer turns QuickEdit off from startup until exit, so Shift+drag no longer starts a selection that freezes the viewer. Edit > Mark in the window menu still selects text, and output pauses until the selection ends.
- On Windows, keys pressed while a model loads are discarded when the viewer starts, as on POSIX. A `Q` pressed during a slow load no longer quits before the first frame.
- On Windows, quitting with Ctrl+C or Ctrl+Break exits with status `0xC000013A` (`STATUS_CONTROL_C_EXIT`) instead of 0, so `rasterminal model.obj && next` no longer runs `next` after an interrupt. cmd and PowerShell report it as `-1073741510`.
- On Windows 10 version 1903 and later, models and their textures open from paths with non-ASCII characters, such as a user folder named `José`. Formats loaded through Assimp failed on any non-ASCII path, and the other formats failed on characters outside the system's ANSI code page.
- On Windows builds made with MSVC, the frame cap no longer stops working after a few days of system uptime. The loop then stopped sleeping between frames and kept a CPU core busy, even with nothing to redraw.
- Building on 32-bit Arm with GCC no longer fails in the bundled zlib and meshoptimizer.

## [v0.1.0-alpha.2] - 2026-09-08

### Added

- Native-resolution graphics through the kitty and sixel protocols. `--graphics kitty|sixel|blocks|auto` selects the backend; `auto` prefers kitty, then sixel, and falls back to half-blocks. Local kitty sessions use shared memory, remote sessions send compressed frames, and sixel uses its fixed 240-color palette. Capability detection prevents a forced pixel backend from failing silently. Pixel graphics are unavailable under tmux and GNU screen.
- Synchronized output on terminals that support it, so complete frames appear at once.
- Built-in support through Assimp 6.0.6 for more than 40 additional model formats. It imports static geometry, scene transforms, common materials and textures. OBJ, PLY, STL and glTF/GLB continue to use only their native loaders.
- A free-flying camera selected with `--first-person`. WASD moves, `E` and `V` move along world up, arrows and mouse drag look around, and `+`, `-` and the wheel adjust speed. `--first-person-speed` sets the initial speed. The camera has no gravity or collision and can pass through geometry.
- `--yaw`, `--pitch` and `--zoom` for the initial camera pose. They also set the benchmark camera and the state restored by `R`.
- Automatic 24-bit or 256-color output, with perceptual palette matching for 256-color terminals. `--color truecolor|256|auto` overrides detection. Kitty images remain 24-bit and sixel images use 240 colors, so the option affects only the HUD with those backends.
- `--spin-speed` and `--spin-direction left|right` for auto-rotation.
- `--input` and `--no-input`. The latter ignores every keyboard and mouse binding except `Q` and Ctrl+C while leaving resize handling and auto-rotation active.
- Positive and negative forms for every state flag, including `--spin`/`--no-spin`, `--ao`/`--no-ao` and `--hud`/`--no-hud`. When both forms appear, the later one wins.
- CMake install and uninstall targets, plus a `rasterminal(1)` man page.

### Changed

- Rendering is faster, especially when large triangles fill a high-resolution frame. On a 16-thread laptop, Phong frame time at 1920x1080 fell from 61 ms to 9 ms for Sponza and from 202 ms to 94 ms for a dense jungle scene. Alpha-blended scenes improved by two to eight times. Wireframe rendering is unchanged.
- glTF and GLB files with many mesh primitives load faster. Load time for a 645,000-triangle, 113-primitive model fell from 1.9 seconds to 0.6 seconds on a 16-thread laptop. Single-primitive models are unaffected.
- Model loading and every rendering backend now use the system's hardware concurrency by default. Bare `-j` has the same effect, while `-j N` overrides the count for both loading and rendering.
- Idle half-block sessions no longer redraw the model. Rendering resumes immediately after input, resize or auto-rotation.
- The default frame cap is now 30 fps instead of 60. Use `-f 60` to restore the previous cap.
- The HUD is now a full-width status bar that drops less useful fields as the terminal narrows. It measures display columns correctly and safely shortens or sanitizes problematic filenames.
- `Q` and Ctrl+C are now the only quit controls. Escape sequences are buffered and parsed as complete units, so unsupported keys and partial terminal replies no longer quit the viewer or trigger unrelated bindings.
- `R` restores the launch state selected by command-line flags, including camera pose, shading, lighting, background, wireframe color, spin, culling and texturing.
- `--cull` and `--texture` are now paired boolean flags with `--no-cull` and `--no-texture`. Their former values and the `-c` and `-t` aliases have been removed.
- Interactive mode now reports an error when stdin or stdout is not a terminal, `TERM=dumb`, or the Windows console cannot process ANSI escapes. `--bench`, `--help` and `--version` still work with redirected streams.
- Bright lit surfaces use a soft highlight rolloff instead of clipping to flat white. Midtones, shadows, unlit materials, wireframe, HUD and background are unchanged.
- Building now requires CMake 3.22 or newer.

### Removed

- The Makefile. CMake is now the only build system. The binary is written to the build directory, and the `portable`, `dist` and `debug` presets replace their former Make targets.
- Numeric aliases for `--shading`, `--bg`, `--lighting` and `--wireframe-color`. Use the named values.
- Shadow mapping and `--no-shadow`. A single model with no ground plane has little use for cast shadows, while the shadow map cost load and frame time. Baked ambient occlusion remains available.

### Fixed

- Terminal teardown on POSIX no longer loses cleanup escapes when Ctrl+S has paused output. Linux releases the pause before cleanup; systems that queue stopped output retain the cleanup until Ctrl+Q. Quitting under XOFF no longer leaves the alternate screen, hidden cursor, or mouse tracking active.
- rasterminal restores Windows console modes and the output code page after normal exits, Ctrl+C, and Ctrl+Break. It clears queued mouse reports and handles Ctrl+C when processed input was inherited disabled, so the shell receives no stale escapes and keeps its original input behavior.
- POSIX interactive startup now stops safely if raw input mode cannot be enabled. Terminal restoration retries interrupted or transient failures instead of leaving the shell in raw mode.
- POSIX sessions now restore terminal state before terminating from `SIGINT`, `SIGTERM`, `SIGQUIT`, or `SIGHUP`, and preserve the signal termination status. `SIGINT` and `SIGTERM` therefore report their usual shell statuses, typically 130 and 143, instead of 0.
- POSIX job control restores the terminal before suspending the viewer. `fg` resumes rendering with a full redraw; `bg` leaves the viewer idle without reclaiming the terminal. Suspension also works during startup queries and with `--no-input`.
- Triangle coverage is more accurate. Long, nearly horizontal edges no longer bleed beyond their triangles, and shared edges have fewer pinholes.
- Malformed models with non-finite texture coordinates or undersized glTF vertex attributes are rejected instead of reading uninitialized or out-of-bounds memory.
- Valid STL files no longer fail when their opening text confuses the ASCII/binary heuristic. STL coordinates are also remapped from the format's usual Z-up convention so models load upright. ASCII STL lines longer than 64 KB are rejected as malformed.
- PLY rejects missing or unknown format declarations instead of treating them as ASCII.
- Input parsing no longer waits for incomplete escape sequences on POSIX. Modified wheel events, horizontal scrolling, malformed mouse reports, interrupted drags and unbound keys no longer cause jumps or cancel held movement.
- Windows falls back to 80x24 when the console cannot report a valid size. Files of 2 GB or more now use 64-bit file sizing.
- `--threads` values above the hardware thread count are clamped consistently, and `--bench-size` rejects dimensions whose pixel count overflows the addressable range.
- Horizontal orbit follows the input direction when the view is upside down. The HUD frame-rate counter now includes sub-millisecond frames and no longer starts at zero on light models.
- glTF now supports the ratified `KHR_meshopt_compression` name, its `COLOR` filter, and sparse accessors.
- CMake handles mixed C and C++ compiler configurations correctly and no longer applies C++ or LTO flags to vendored C sources.
- Release builds no longer fail on AVX10-capable CPUs because of Clang's promotion warning.

## [v0.1.0-alpha.1] - 2026-06-27

First public prerelease.

### Added

- CPU rasterization pipeline: model/view/projection transforms, perspective-correct triangle rasterization, z-buffer depth testing, backface culling, Blinn-Phong lighting, and order-independent alpha-blended transparency through an exact per-pixel A-buffer.
- Shading modes: wireframe, flat, and Phong.
- Shadow mapping with alpha-cutout support and baked ambient occlusion.
- Texturing: bilinear sampling with per-texture Repeat/Clamp/Mirror wrap modes, alpha cutout, and normal/metallic/emissive/occlusion maps.
- Compressed texture and geometry support: KTX2/Basis with ETC1S/UASTC, WebP, Draco mesh compression, and meshopt-compressed buffer views.
- Model formats: OBJ/MTL, ASCII and little- or big-endian binary PLY, ASCII and binary STL, and glTF 2.0 / GLB.
- Multithreaded worker pool driving the opaque, transparent-accumulate, and resolve phases.
- Unicode half-block output using `▀` and 24-bit ANSI color; two vertical pixels per terminal cell.
- Interactive controls: keyboard plus mouse drag-orbit and scroll-zoom, auto-rotation, and a HUD status line.
- CLI flags for initial shading/background/lighting/wireframe color, culling, texturing, threads, frame cap, headless benchmarking, crease angle, and the `--no-shadow`/`--no-ao`/`--no-hud` toggles.
- Cross-platform support: Linux, macOS, and Windows, including 32-bit ILP32 builds.
- Make and CMake build systems, each with release, portable, and self-contained dist variants.

[Unreleased]: https://github.com/PavolUlicny/rasterminal/compare/v0.1.0-alpha.2...HEAD
[v0.1.0-alpha.2]: https://github.com/PavolUlicny/rasterminal/releases/tag/v0.1.0-alpha.2
[v0.1.0-alpha.1]: https://github.com/PavolUlicny/rasterminal/releases/tag/v0.1.0-alpha.1
