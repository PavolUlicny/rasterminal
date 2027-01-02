# Changelog

<!-- markdownlint-configure-file {"MD024": {"siblings_only": true}} -->

User-visible changes to rasterminal.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
Release versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

This release replaces the renderer. rasterminal now draws physically based materials on the GPU, through Vulkan or Metal, or on the CPU with the same features. Most keys and several options changed, and the old names are gone. The Removed section lists each replacement.

### Added

#### Rendering

- A GPU backend on Vulkan 1.2, and on Metal for Macs with Apple silicon. `--backend` and `--gpu` choose what draws. Without a usable GPU, or after the device is lost twice, rasterminal draws on the CPU and says why.
- Shaders compile in the background. The old look stays on screen, and keeps moving, until a new one is ready.
- A new CPU backend that shades eight pixels at a time on every thread, with the vector instructions of x86, arm64, POWER, LoongArch and IBM Z.
- PBR materials for every format, with normal, occlusion and emissive maps. Phong materials are converted.
- Material layers: clearcoat, specular, sheen, iridescence, anisotropy, transmission, volume, dispersion, diffuse transmission and diffuse roughness, from glTF, and from FBX and MTL where those formats have them.
- Image-based light from a built-in studio environment, the file's own, or `--environment FILE`. `--environment-intensity` and `--environment-rotation` adjust it.
- The file's point, spot and directional lights, and a `--headlight`.
- `--shadows`, `--ground` and `--ao` for shadows, a ground that catches them and ambient occlusion.
- `--tone-mapping` and `--exposure`.
- `--style pbr|solid|unlit|wireframe` and `--inspect base-color|normals|uv-checker`, with `--edges`, `--flat-shading` and `--backface-highlight` on top.
- Points and lines, with `--point-size`, `--point-shape` and `--line-width`.
- `--background` and `--background-color` for a gradient, a color or the environment, and `--transparent-background` for PNGs and kitty graphics.
- `--supersample` and `--fxaa` for smoother edges. By default rasterminal picks the largest supersampling factor that suits the output size and backend.
- Mipmaps and anisotropic texture filtering.
- Additive and multiply blending.

#### Viewer

- Animation for glTF, FBX and Assimp formats, with skinning and morph targets. `Space` plays, `,` and `.` step, `{` and `}` choose. Files open paused.
- The file's cameras with `C`, standard views, orthographic projection and an exact camera from the command line.
- Panning, zoom toward the cursor, and a double-click that moves the pivot.
- Material variants with `V`.
- `Tab` switches first-person mode on and off.
- Several files or a directory in one session, with `[` and `]`.
- Reload when the file changes, on by default. `--no-watch` turns it off.
- Screenshots with `Ctrl+P`.
- A config file for options and key bindings.
- A new status bar, and a help screen on `?` that lists every key.
- `--info` reports what a file holds, and `--formats` lists the formats.
- `--up` and `U` set the up axis.

#### Output

- `--output` renders a PNG without a terminal, or an image sequence when the name has `{frame}`.
- Over slow connections, motion stays smooth. rasterminal measures how fast the terminal answers, shrinks moving frames to match, and sends the sharp picture when nothing moves. `--target-fps` sets the frame rate to aim for and `--motion-quality` how far the quality may drop.
- A terminal that is slow itself, such as WezTerm with sixel, keeps its picture sharp while moving when a rougher one would hardly be faster.
- Inside tmux 3.6 and later, rasterminal keeps up with a slow SSH connection. In older tmux, GNU screen, zellij and mosh over SSH, and on a Windows machine reached over SSH, it draws 10 small frames a second unless `--target-fps` or `--motion-quality` says otherwise.
- Large pictures inside tmux no longer make it throw output away and stand still, which tmux 3.7 and later did even on a fast terminal.
- Without pixel graphics, every cell is drawn with the block character and the two colors that fit its part of the picture best, which shows far more detail than half-blocks. `--glyphs` chooses the characters, for fonts that lack some.
- `--bench-graphics` measures terminal encoding, `--bench-json` prints JSON, and `--gpu-validation` turns on the graphics API's validation.

#### Formats

- A native FBX loader. More files open, including ASCII files from FBX 6, and loading is about three times faster.
- A native OFF loader, with face colors, texture coordinates and point clouds.
- KTX2, WebP and DDS textures in every model format.
- glTF instancing, specular-glossiness materials, node visibility, LODs and `KHR_animation_pointer`, which animates materials, texture transforms, lights, cameras and visibility too.
- Animated lights, cameras and visibility in FBX files.
- PBR statements in MTL files, facet colors in binary STL files, and triangle strips and several textures in PLY files.
- MikkTSpace tangents for normal maps without stored ones.

#### Platforms

- Release binaries for Linux arm64 and Intel Macs. The Intel Mac binary draws on the CPU, or through MoltenVK where that is installed.
- The Linux and macOS archives include the man page.

### Changed

#### Behavior

- Models draw with PBR shading, a studio environment and a gradient background. Before, they used Blinn-Phong lighting on black.
- `--ao` is now a screen-space effect and off by default.
- `--cull` hides back faces only of single-sided materials. Formats that do not state sidedness, such as OBJ and STL, show theirs.
- `--yaw` and `--pitch` take any angle, `--zoom` any factor above 0, and all three apply after `--view`.
- `--bench` and `--threads` need a number. `--bench` renders at 1920x1080 by default and reports the median, 95th percentile and maximum of each stage.
- Option values are case-sensitive, so `--graphics KITTY` is an error. Short options no longer combine.
- Usage errors exit with status 2 instead of 1.
- `R` resets the camera only, not every setting.
- The status bar shows the frame rate only with `P` or `--show-fps`. While moving frames have a lower quality, it shows that too.
- Most keys changed:
  - `M` changes the style. `1`, `3`, `7` and `9` are now views.
  - `Space` plays the animation. `O` spins the model.
  - The arrow keys orbit. `W` `A` `S` `D` move only in first-person mode.
  - `L`, `C`, `B` and `S` now mean headlight, camera, background and shadows.
- On Linux and macOS the viewer opens the controlling terminal itself, so stdin and stdout can be redirected. `TERM=dumb` gets 256 colors instead of an error.
- `--graphics auto` finds kitty graphics in WezTerm, Konsole, Rio and VS Code, and sixel in Contour. It checks that the terminal can draw a PNG before it trusts the answer.
- Kitty graphics sends PNG images when it cannot use shared memory. When the connection is too slow for them, moving frames use 256 colors that follow the scene, and are larger and more frequent for it.
- In zellij over SSH `--graphics auto` picks block characters, because zellij passes images on too slowly there.
- Sixel images use a palette that follows the scene, so colors are much closer. Moving frames send only the part that changed, in terminals where that works.

#### Loading

- OBJ files load faster. An 850 MB file takes 2.9 seconds instead of 8.1 on a 16-thread laptop. Assimp formats load about 1.6 times faster.
- Malformed files fail with an error instead of loading in part. So do glTF files that require an unsupported extension.
- PLY headers are limited to 1 MB, with lines up to 64 KB.
- KTX2 cube maps and texture arrays no longer load as textures. AMF textures no longer load either.
- OpenGEX files always load as Z-up, the format's default.
- Textures missing from their stored path are also searched for by name in the model's directory. Notes name each texture that is replaced, missing or broken.
- On Windows, texture names inside models are read as UTF-8. Non-ASCII names in an older system code page no longer open.

#### Building and releases

- Building needs a C++20 compiler. The GPU backend also needs slangc 2026.24.2, which CMake downloads. `-DRASTERMINAL_GPU=OFF` builds without it.
- Building on Windows needs clang-cl or MinGW-w64. `cl.exe` no longer works.
- Linux binaries run on glibc 2.28 and newer, macOS binaries on macOS 13.3 and newer.
- x86 binaries pick SSE2, SSE4 or AVX2 code when they start.

### Removed

| Removed | Use instead |
| --- | --- |
| `--shading wireframe`, `-s wireframe` | `--style wireframe` |
| `--shading flat`, `-s flat` | `--flat-shading` |
| `--shading phong`, `-s phong` | `--style pbr`, the default |
| `--bg COLOR`, `-b COLOR` | `--background color --background-color '#rrggbb'` |
| `--lighting`, `-l` | `--environment`, `--headlight` and the file's own lights |
| `--wireframe-color`, `-w` | `--edge-color '#rrggbb'` |
| `--texture`, `--no-texture` | `--textures`, `--no-textures` |
| `--fps N`, `-f N` | `--max-fps N` |
| bare `--fps`, bare `-f` | `--max-fps none` |
| `-S` | `--spin` |
| `-B N` | `--bench N` |
| bare `--bench`, bare `-B` | `--bench 200` |
| bare `-j`, bare `--threads` | Leave it out |
| `--color 24bit` | `--color truecolor` |

- The lighting modes, wireframe colors and background presets, with their keys.

### Fixed

#### Formats

- OBJ and PLY: concave polygons, also with holes, no longer cover area outside their outline.
- OBJ and MTL: a backslash at the end of a line continues it.
- PLY: files that mix face sizes, or end header lines with a lone carriage return, load. Face colors keep their alpha, and stored normals stay.
- Collada: old files that mark opaque materials with transparency 0 are no longer invisible.
- AC3D: models load upright.
- Blender: materials of files saved by Blender 2.8 and newer are no longer black.
- X3D: texture transforms apply, shininess follows the format, and shapes without texture coordinates show their texture.
- 3MF: colors are read as sRGB.
- AMF: zipped files load.
- PGM and PPM: 16-bit samples and low maximum values decode correctly.
- LightWave, NFF and others: textures with a sphere, cylinder or plane projection show up.

#### Terminals and systems

- Ghostty 1.3.1 no longer crashes over SSH.
- xterm shows detailed sixel frames instead of nothing, and mintty no longer collects every sixel frame in memory.
- foot before 1.17 on a scaled display draws sixel images at the right size.
- mintty gets 24-bit color.
- GNU screen shows no leftover picture after quitting.
- Linux and macOS: quitting while the terminal or SSH link has stopped reading restores the terminal.
- A crash restores the terminal, on Windows too.
- Windows: models and textures open from paths with non-ASCII characters, and from paths of 260 characters or more when long paths are enabled.
- Windows: accents and Japanese characters print correctly.
- Windows: a click in a console with QuickEdit on no longer freezes the viewer. Shift+drag no longer selects text. Use Edit > Mark in the window menu.
- Windows: Ctrl+C exits with status `0xC000013A` instead of 0, no longer waits for a keypress, and keys typed while a model loads are discarded.
- Windows: the frame cap keeps working after days of uptime.
- macOS: `man rasterminal` prints no compatibility warning.
- 32-bit Arm: building with GCC works.

## [v0.1.0-alpha.2] - 2026-09-08

### Added

- Native-resolution graphics through the kitty and sixel protocols. `--graphics kitty|sixel|blocks|auto` selects the backend; `auto` prefers kitty, then sixel, and falls back to half-blocks. Local kitty sessions use shared memory, remote sessions send compressed frames, and sixel uses its fixed 240-color palette. Capability detection prevents a forced pixel backend from failing silently. Pixel graphics are unavailable under tmux and GNU screen.
- Synchronized output on terminals that support it, so complete frames appear at once.
- Built-in support through Assimp 6.0.5 for more than 40 additional model formats. It imports static geometry, scene transforms, common materials and textures. OBJ, PLY, STL and glTF/GLB continue to use only their native loaders.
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
