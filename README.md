# rasterminal

[![CI](https://github.com/PavolUlicny/rasterminal/actions/workflows/ci.yml/badge.svg)](https://github.com/PavolUlicny/rasterminal/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/PavolUlicny/rasterminal?include_prereleases&sort=semver)](https://github.com/PavolUlicny/rasterminal/releases)
[![License: MIT](https://img.shields.io/github/license/PavolUlicny/rasterminal?color=blue)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)](https://en.cppreference.com/w/cpp/20)
![Platforms](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey)
![Dependencies](https://img.shields.io/badge/dependencies-vendored-brightgreen)
[![Last commit](https://img.shields.io/github/last-commit/PavolUlicny/rasterminal)](https://github.com/PavolUlicny/rasterminal/commits/main)

**A 3D model viewer for the terminal.**

rasterminal opens glTF, FBX, OBJ, PLY, STL and 40 more formats and draws them in the terminal with physically based shading, image-based lighting, shadows and animation. It renders on the GPU through Metal on Macs with Apple silicon and through Vulkan elsewhere, or on the CPU when no usable GPU is present, and shows the image through kitty graphics, sixel or Unicode half-blocks. It needs no display server, so it works over SSH.

![rasterminal spinning a boombox, then turning on shadows, the Solid style and the normals view](assets/demo.gif)

[Quick start](#quick-start) · [Downloads](#downloads) · [Build](#build-from-source) · [Usage](#usage) · [Controls](#controls) · [Terminals](#terminal-support) · [Formats](#supported-formats)

## Quick start

Download a [release binary](#downloads), or [build from source](#build-from-source). Then fetch a sample model and open it:

```sh
curl -fsSL -o BoomBox.glb \
  https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/BoomBox/glTF-Binary/BoomBox.glb
./rasterminal BoomBox.glb    # ./build/rasterminal after a source build
```

Drag to orbit, scroll to zoom and press `?` for every key. `M` changes the style, `S` and `G` turn on shadows and the ground, `O` spins the model and `Q` quits.

The [Khronos glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets) have many more models to try.

| PBR | Solid | Unlit | Wireframe |
| --- | --- | --- | --- |
| ![PBR style](assets/style-pbr.png) | ![Solid style](assets/style-solid.png) | ![Unlit style](assets/style-unlit.png) | ![Wireframe style](assets/style-wireframe.png) |

| Normals inspection view | Shadows, ground and ambient occlusion |
| --- | --- |
| ![normals inspection view](assets/inspect-normals.png) | ![shadows on the ground](assets/lighting.png) |

The model credits are in [`assets/README.md`](assets/README.md).

## Downloads

Each [release](https://github.com/PavolUlicny/rasterminal/releases) has one executable per platform, with SHA-256 checksums. The shaders and the default environment are built into it.

| Platform | Architecture | Archive |
| --- | --- | --- |
| Linux | x86_64, arm64 | `.tar.gz` |
| macOS | arm64, x86_64 | `.tar.gz` |
| Windows | x86_64 | `.zip` |

Linux binaries statically link libstdc++ and libgcc and need glibc 2.28 or newer, as on RHEL 8, Debian 10 and Ubuntu 20.04. The macOS binaries need macOS 13.3 or newer; `arm64` is for Apple silicon and `x86_64` for Intel Macs. Windows binaries statically link the C runtime.

The macOS arm64 binary's GPU backend draws with Metal, which needs nothing installed. Elsewhere rasterminal loads Vulkan when it starts. Without a Vulkan loader, a driver or a GPU that has the features it needs, it renders on the CPU and says why. On Linux the loader is `libvulkan.so.1`, from a package such as `libvulkan1`; on Windows the GPU driver installs it.

Replace `<platform>` with `linux-x86_64`, `linux-arm64`, `macos-arm64` or `macos-x86_64`:

```sh
tar xzf rasterminal-<version>-<platform>.tar.gz
cd rasterminal-<version>-<platform>
./rasterminal <model>
```

The macOS binaries are not signed or notarized. If macOS refuses to run one because it was downloaded, check the archive against the release's `checksums.txt`, then remove the quarantine attribute:

```sh
xattr -d com.apple.quarantine rasterminal
```

On Windows, extract the `.zip` and run `rasterminal.exe` in Windows Terminal or another terminal with UTF-8 and ANSI escape support. Legacy `cmd.exe` is not supported. Paths of 260 characters or longer open only when [long paths are enabled](https://learn.microsoft.com/en-us/windows/win32/fileio/maximum-file-path-limitation#enable-long-paths-in-windows-10-version-1607-and-later) in Windows.

On Intel Macs rasterminal renders on the CPU and has no Metal backend. With a Vulkan loader and MoltenVK installed it picks the GPU through them, but nobody has tried that on an Intel Mac's GPU yet. If the picture is wrong there, use `--backend cpu` and please [report it](https://github.com/PavolUlicny/rasterminal/issues). MoltenVK 1.4.2 prints false warnings about blending to stderr; its main branch fixes them. On Apple silicon, `--gpu vulkan` uses a Vulkan driver in place of Metal: MoltenVK, or KosmicKrisp, which the LunarG Vulkan SDK for macOS includes and which needs macOS 26 or newer.

## Build from source

You need CMake 3.22 or newer, a C++20 compiler and a C compiler. GCC, Clang, AppleClang, clang-cl and MinGW-w64 are supported. MSVC's own compiler, `cl.exe`, is not. macOS builds need macOS 13.3 or newer. Every library is in the repository.

On Apple silicon the build compiles the Metal shaders with Xcode's `metal` compiler when it works; Xcode 26 and later install it with `xcodebuild -downloadComponent MetalToolchain`. Without it the build embeds the shader source instead, which macOS compiles when rasterminal first uses each shader, so the first start, and the first after a macOS update, takes longer. Universal macOS builds need `-DRASTERMINAL_GPU=OFF`.

The GPU backend's shaders are written in [Slang](https://shader-slang.org/) and compiled at build time by slangc 2026.22.1, the only version the build accepts. `tools/install_slangc.sh` downloads that release for Linux, macOS or Windows (under Git Bash or MSYS2), checks its SHA-256, unpacks it and prints its `bin` directory. CMake finds slangc on `PATH`, under `$SLANG_DIR`, in `~/.local/opt/slang-2026.22.1` (`%USERPROFILE%\.local\opt\slang-2026.22.1` on Windows), or at `-DRASTERMINAL_SLANGC=/path/to/slangc`. On musl systems such as Alpine, the Linux slangc needs the `gcompat` and `libstdc++` packages. Without slangc, configuring fails with a message that says where to get it; `-DRASTERMINAL_GPU=OFF` builds the CPU backend alone. 32-bit builds always leave out the GPU backend.

```sh
git clone https://github.com/PavolUlicny/rasterminal.git
cd rasterminal
tools/install_slangc.sh ~/.local/opt/slang-2026.22.1
cmake -B build
cmake --build build -j 8
./build/rasterminal --version
```

Presets configure, build and test in one step each:

```sh
cmake --preset release
cmake --build --preset release
ctest --preset release
```

| Preset | Configuration |
| --- | --- |
| `release` | Release build tuned for the build machine |
| `portable` | Release build without `-march=native`; on x86 it picks SSE2, SSE4 or AVX2 code at run time |
| `dist` | Portable release with static libstdc++ and libgcc on Linux |
| `debug` | Debug build |
| `reldbg` | Optimized build with debug symbols |
| `clang` | Release build with Clang |
| `windows` | Release build with clang-cl, on Windows only |

Linux builds link glibc dynamically, also with `dist`, so a binary needs a glibc at least as new as the one it was built against. `tools/build_release_linux.sh` builds the release binary in the `manylinux_2_28` image and checks that it needs nothing newer than glibc 2.28.

On Windows, install Visual Studio with the components "C++ Clang Compiler for Windows" and "MSBuild support for LLVM (clang-cl) toolset". clang-cl uses Microsoft's headers and libraries. Without `-T ClangCL` CMake picks `cl.exe` and configuring stops with an error. `install_slangc.sh` prints the `bin` directory in Windows form; put it on `PATH` or pass `-DRASTERMINAL_SLANGC` if CMake does not find slangc in the default directory:

```powershell
cmake -B build -T ClangCL
cmake --build build --config Release -j 8 --target rasterminal rasterminal_tests
ctest --test-dir build -C Release --output-on-failure
```

With Ninja, use Developer PowerShell or a prompt set up by `vcvars`, and pass `-G Ninja -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl` instead of `-T ClangCL`.

A MinGW-w64 build needs `libstdc++-6.dll`, `libgcc_s_seh-1.dll` (`libgcc_s_dw2-1.dll` for 32-bit) and `libwinpthread-1.dll` beside the binary, unless it links them in with `-DCMAKE_EXE_LINKER_FLAGS=-static`.

The install target writes the binary, the man page, this README, the license and the notices under the GNU directory layout, with `/usr/local` as the default prefix:

```sh
sudo cmake --install build
sudo cmake --build build --target uninstall
cmake --install build --prefix ~/.local
```

`uninstall` removes the files listed in the build directory's `install_manifest.txt`. Pass it the same `DESTDIR` as the install.

## Usage

```sh
rasterminal [OPTION]... FILE...
```

`man rasterminal` and `rasterminal --help` list every option and key. rasterminal is a pre-1.0 project, so options and keys can still change between releases. Some common ones:

```sh
# Styles and inspection views
rasterminal --style solid --edges model.obj
rasterminal --inspect normals model.glb

# Lighting
rasterminal --shadows --ground --ao model.glb
rasterminal --environment studio.hdr --environment-rotation 90 --tone-mapping agx model.glb
rasterminal --environment none --headlight model.stl

# Camera
rasterminal --view iso --zoom 1.5 model.glb
rasterminal --camera 0 scene.gltf            # the file's first camera
rasterminal --projection orthographic --view top part.stl

# Animation and material variants
rasterminal --play --animation-speed 0.5 Fox.glb
rasterminal --variant 1 MaterialsVariantsShoe.glb

# Several files, or a directory, cycled with [ and ]
rasterminal models/

# Headless PNG output and image sequences
rasterminal -o boombox.png --size 1920x1080 BoomBox.glb
rasterminal -o '{model}_{frame:4}.png' --output-fps 24 Fox.glb
```

Styles are PBR, Solid, Unlit and Wireframe. Solid ignores textures and lights the model with a studio rig or a matcap. The inspection views show the base color, the normals or a UV checker in place of the lit image.

The default light is a studio environment built into the binary. The file's own lights are used too. With `--environment none`, a scene without lights gets a headlight. Shadows, the ground shadow catcher and ambient occlusion are off by default, because each costs frame time.

`--output` renders without a terminal and exits. A name with `{frame}` renders the whole animation, one PNG per frame. `--watch`, on by default, reloads a file when it changes on disk, and `Ctrl+P` saves a screenshot without the HUD.

### Config file

rasterminal reads `rasterminal/config` from the platform's config directory. On Windows that is `%APPDATA%`. Elsewhere it is `$XDG_CONFIG_HOME` when that is an absolute path, otherwise `~/Library/Application Support` on macOS and `~/.config` on Linux and the BSDs. `--config FILE` reads another file and `--no-config` reads none. Each line is an option without its dashes, or a key binding:

```ini
style = solid
shadows = true
max-fps = 60
key.screenshot = f12
key.toggle-hud = none
```

Command-line options override the file. `rasterminal --help` names every action under the key it is bound to.

## Controls

| Key | Action |
| --- | --- |
| Drag, arrow keys | Orbit |
| Right or middle drag, Shift+arrow keys | Pan |
| Scroll, `+`, `-` | Zoom |
| Double-click | Move the pivot to the surface under the cursor |
| `F`, `R` | Frame the scene, reset the camera |
| `1` `3` `7` `9`, `5` | Front, right, top and opposite views; perspective or orthographic |
| `M`, `I` | Next style, next inspection view |
| `S`, `G`, `A`, `L` | Shadows, ground, ambient occlusion, headlight |
| `E`, `N`, `K`, `T`, `B` | Edges, flat shading, back faces, textures, background |
| `C`, `V` | Next camera, next material variant |
| `Space`, `,` `.`, `{` `}` | Play or pause, step, change animation |
| `O`, `Tab` | Spin, first-person mode |
| `[` `]`, `Ctrl+R`, `Ctrl+P` | Previous or next file, reload, screenshot |
| `?`, `H`, `P` | Help screen, hide the HUD, show fps |
| `Q`, `Ctrl+C` | Quit |

In first-person mode, `W` `A` `S` `D` move, `E` and `V` move up and down, the arrow keys and dragging look around, and scrolling changes the speed. Shift with a letter key reverses most cycles.

On Linux and macOS, `Ctrl+Z` suspends the viewer and restores the terminal; `fg` resumes it. `--no-input` ignores every key and mouse control except the quit key, `Q` unless rebound, and `Ctrl+C` and `Ctrl+Z`.

## Terminal support

rasterminal asks the terminal what it supports when it starts, and picks the first of these that works:

| Protocol | Image | Terminals |
| --- | --- | --- |
| Kitty graphics | Full resolution, 24-bit | kitty, Ghostty and other terminals with the kitty graphics protocol. Local sessions pass frames through shared memory, remote ones send compressed data. |
| Sixel | Full resolution, a palette fitted to each frame, 24 to 64 colors by default | foot, mlterm, Windows Terminal 1.22 or later, and xterm started with sixel enabled, such as `xterm -ti vt340` |
| Half-blocks | Two pixels per cell | Any terminal with UTF-8 and ANSI color |

`--graphics` picks a protocol and `--color` overrides the color depth that rasterminal reads from `COLORTERM`, `TERM`, `TMUX` and `STY`. Under tmux and GNU screen it draws half-blocks, because it does not pass kitty or sixel graphics through a multiplexer.

Busy sixel frames can pass xterm's default `maxStringParse` limit, and frames then disappear. Start xterm with `xterm -xrm '*maxStringParse: 10000000'`.

On Linux and macOS the viewer draws on the controlling terminal, so stdin and stdout can be redirected. On Windows both must be the console, and the console must process ANSI escapes. The mouse controls need a terminal that reports the mouse. `--output`, `--bench`, `--info`, `--formats`, `--help` and `--version` run without a terminal.

## Supported formats

`rasterminal --formats` lists every extension.

| Format | Loader | What it reads |
| --- | --- | --- |
| glTF 2.0, GLB | native, on cgltf | PBR materials, textures, vertex colors, cameras, lights, animation, skins, morph targets, material variants, points and lines |
| FBX | native, on ufbx | Binary and ASCII; node hierarchy, Phong and PBR materials, embedded textures, cameras, lights, animation, skins and blend shapes |
| OBJ, MTL | native | Polygons of any size, smoothing groups, Phong and PBR materials with diffuse, normal or bump, emissive, roughness, metallic, sheen and clearcoat maps |
| PLY | native | ASCII and binary of either byte order, polygons and triangle strips, vertex and face colors, MeshLab `TextureFile` textures, points |
| STL | native | ASCII and binary, VisCAM/SolidView and Materialise Magics facet colors |
| OFF | native | ASCII in all its variants (`COFF`, `NOFF`, `STOFF`, `4OFF`, `nOFF`), polygons of any size, vertex and face colors, points and lines |
| Collada, 3DS, Blender, X3D, 3MF, IFC, LightWave and more | Assimp | Geometry, transforms, common materials and textures, cameras, lights, animation and lightmaps |

The glTF loader reads these extensions:

- Geometry: `KHR_draco_mesh_compression`, `EXT_meshopt_compression`, `KHR_meshopt_compression`, `KHR_mesh_quantization`, `EXT_mesh_gpu_instancing`, `MSFT_lod` (the most detailed level draws), `KHR_node_visibility`.
- Textures: `KHR_texture_basisu`, `EXT_texture_webp`, `MSFT_texture_dds`, `KHR_texture_transform`.
- Materials: `KHR_materials_unlit`, `KHR_materials_pbrSpecularGlossiness`, `KHR_materials_emissive_strength`, `KHR_materials_ior`, `KHR_materials_variants`, `KHR_materials_specular`, `KHR_materials_clearcoat`, `KHR_materials_sheen`, `KHR_materials_iridescence`, `KHR_materials_anisotropy`, `KHR_materials_transmission`, `KHR_materials_volume`, `KHR_materials_dispersion` and `KHR_materials_diffuse_transmission`.
- Lights and animation: `KHR_lights_punctual`, `EXT_lights_image_based`, `KHR_animation_pointer` (node transforms and morph weights).

Other `KHR_materials` extensions are ignored with a note, unless the file requires them. `KHR_gaussian_splatting` primitives draw as plain points. A file that requires any other extension does not load.

Textures load by their content in every format: PNG, JPEG, BMP, TGA, GIF (first frame), PSD, Softimage PIC, Radiance HDR, OpenEXR, binary PGM and PPM, KTX2 (Basis Universal, not HDR), WebP (not animated) and DDS (no cube maps or arrays). Environment images for `--environment` can be any of them; `--formats` lists them.

## How it works

Loaders read each file into one scene description. A preparation step turns it into the form both backends draw: meshes with normals and MikkTSpace tangents, materials converted to one PBR model, mipmapped textures, and the environment filtered for image-based lighting. A scene runtime then poses the scene for each frame: it plays animations, skins and morphs meshes on the CPU, and picks the shadow-casting lights.

Two backends render that frame, and both use a visibility buffer: they first draw which triangle covers each pixel, then shade every pixel once.

- The GPU backend runs on Metal on Macs with Apple silicon and on Vulkan 1.2. Its shaders are written in Slang, compiled at build time to SPIR-V for Vulkan and to Metal libraries for Metal, and built into the binary. On Vulkan it needs descriptor indexing, so Raspberry Pi 4 and 5, PowerVR, Mali Bifrost GPUs such as the G52, and Intel Ivy Bridge to Broadwell GPUs on Linux use the CPU backend. Drivers without geometry shaders, such as Mesa's PanVK on the Mali-G57, G610 and G720, also run it, with more vertex work on dense meshes. Drivers without dynamic rendering, such as the last ones for NVIDIA Kepler and AMD GCN 1 to 3, run it through classic render passes. On Metal it needs macOS 13.3 or newer. When a Mac has both, the device list puts the Metal device before the Vulkan one, and `--gpu` picks a device by index, by part of its name, or by API with `metal` or `vulkan`. Transparent surfaces go into per-pixel fragment lists that are sorted before blending.
- Glass refracts in screen space, as the Khronos glTF Sample Viewer does: a refracting surface shows the image of what lies behind it, shifted by its volume's thickness and blurred by its roughness through a mip chain. Glass with dispersion reads that image up to 24 times along the line from red to blue. Refraction cannot show what is off screen or hidden behind another surface, and glass behind glass is seen without refraction.
- Light shines through closed objects such as lampshades with shadows on, because they cast their shadow from the side turned away from the light. Within a few texels, a shadow map cannot tell such an object from what it touches: a lampshade on a thin wall also glows from a light behind the wall, and a label on it can get a dark patch.
- The CPU backend bins triangles into tiles, rasterizes and shades them on every thread, eight pixels at a time, with the CPU's vector instructions: SSE2, SSE4 or AVX2 on x86, NEON on arm64, and those of Power8 and newer, LoongArch and IBM z14 and newer. `--bench` names the ones in use. Transparent surfaces are sorted exactly per pixel, as on the GPU.

The shading formulas are written once, in a subset of Slang that also compiles as C++, so both backends share the same BRDF, light, shadow, tone mapping and anti-aliasing math. Parity tests render a fixed set of scenes on both backends and compare the images. The two match apart from small differences in edge coverage, texture filtering and floating-point precision.

The finished image goes to the terminal through the chosen protocol, and the HUD draws as a row of text under it.

## Contributing

Use the [issue forms](https://github.com/PavolUlicny/rasterminal/issues/new/choose) for bugs and feature requests, and open an issue before starting anything larger than a small fix. [CONTRIBUTING.md](CONTRIBUTING.md) explains the module layout, the rules for changing both backends together, and the tests.

## Third-party libraries

Every library is vendored under [`vendor/`](vendor/). The [vendor README](vendor/README.md) has the source revisions and update steps, and [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES) the license texts.

| Library | Version | License | Use |
| --- | --- | --- | --- |
| [Assimp](https://github.com/assimp/assimp) | v6.0.6 | BSD-3-Clause plus bundled-component licenses | Import-only loader for formats without a native loader |
| [cgltf](https://github.com/jkuhlmann/cgltf) | master, post-v1.15 | MIT | glTF and GLB parsing |
| [jsmn](https://github.com/zserge/jsmn) | master, post-v1.1.0 | MIT | glTF extension JSON that cgltf does not parse |
| [ufbx](https://github.com/ufbx/ufbx) | v0.25.0 | MIT / Unlicense | FBX parsing |
| [stb_image](https://github.com/nothings/stb) | v2.30 | MIT / Unlicense | PNG, JPEG, BMP, TGA, GIF, PSD, HDR and PNM decoding |
| [tinyexr](https://github.com/syoyo/tinyexr) | v3.4.0 | BSD-3-Clause | OpenEXR textures and environment images |
| [bcdec](https://github.com/iOrange/bcdec) | v0.985 | MIT / Unlicense | BC1 to BC7 decoding for DDS textures |
| [basis_universal](https://github.com/BinomialLLC/basis_universal) | v2_50 | Apache-2.0 | KTX2 and Basis Universal texture transcoding |
| [zstd](https://github.com/facebook/zstd) | bundled with basis_universal v2_50 | BSD-3-Clause | Zstd decompression for KTX2 UASTC payloads |
| [libwebp](https://chromium.googlesource.com/webm/libwebp) | v1.6.0 | BSD-3-Clause + PATENTS | WebP texture decoding |
| [draco](https://github.com/google/draco) | 1.5.9 | Apache-2.0 | Draco mesh decompression for `KHR_draco_mesh_compression` |
| [meshoptimizer](https://github.com/zeux/meshoptimizer) | v1.1 | MIT | meshopt decompression and vertex cache optimization |
| [MikkTSpace](https://projects.blender.org/blender/blender/src/branch/main/intern/mikktspace), Blender's C++ port | Blender v5.3.0 | Apache-2.0 | Tangents for normal maps and anisotropy |
| [miniz](https://github.com/richgel999/miniz) | 3.1.2 | MIT | Deflate for kitty graphics, PNG output and OpenEXR; ZIP reading for 3MF, AMF, IFCZIP and ZAE |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | vulkan-sdk-1.4.363.0 | Apache-2.0 OR MIT | Vulkan API declarations |
| [Highway](https://github.com/google/highway) | 1.4.0 | Apache-2.0 OR BSD-3-Clause | SIMD vectors and run-time CPU dispatch for the CPU renderer |
| [volk](https://github.com/zeux/volk) | vulkan-sdk-1.4.363.0 | MIT | Loads Vulkan at run time, so the binary starts without a Vulkan loader |
| [Vulkan Memory Allocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) | v3.3.0 | MIT | GPU memory allocation |
| [Studio Kontrast 04](https://polyhaven.com/a/studio_kontrast_04), Poly Haven HDRI | 1k `.hdr` | CC0-1.0 | Default environment light |
| [Free blue noise textures](http://momentsingraphics.de/BlueNoise.html), Christoph Peters | 64x64 RGBA | CC0-1.0 | Dithering noise |

## License

rasterminal is under the MIT License. Vendored libraries and assets keep their own licenses. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES).
