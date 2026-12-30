# rasterminal (WIP)

[![CI](https://github.com/PavolUlicny/rasterminal/actions/workflows/ci.yml/badge.svg)](https://github.com/PavolUlicny/rasterminal/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/PavolUlicny/rasterminal?include_prereleases&sort=semver)](https://github.com/PavolUlicny/rasterminal/releases)
[![License: MIT](https://img.shields.io/github/license/PavolUlicny/rasterminal?color=blue)](LICENSE)

**A fast, portable 3D model viewer and renderer.**

> [!WARNING]
> **Work in progress.** rasterminal is changing substantially. Options, keys and the code itself can change at any time, and there is no stable release yet.

rasterminal opens glTF, FBX, OBJ, STL, PLY and over 40 other formats. View models interactively in a terminal, also over SSH, or render them to PNG on a machine with no display. It draws on the GPU, or on the CPU with the same features.

![A flight helmet turning in a kitty terminal, with shadows, the Solid style and the normals view](assets/demo.webp)

- **Fast.** A 213,000-triangle car renders at 1080p in 1.5 ms on integrated graphics and 4.2 ms on a laptop CPU.
- **Portable.** It is one executable for Linux, macOS or Windows. From source it also builds on FreeBSD, musl, Windows on arm64, 32-bit x86, POWER, LoongArch and RISC-V, some of them with the CPU backend only.
- **Physically based.** Image-based lighting, shadows, ambient occlusion, glass, clearcoat, sheen, iridescence and more, on both backends.
- **Animated.** Skinning, morph targets, cameras and material variants from the file.
- **Scriptable.** Headless PNGs, image sequences, scene reports and JSON benchmarks.

| | |
| --- | --- |
| ![Antique camera](assets/gallery-camera.webp) | ![Sci-fi helmet](assets/gallery-scifi.webp) |
| ![Toy car on red cloth](assets/gallery-toycar.webp) | ![Boombox](assets/gallery-boombox.webp) |
| ![Corset on a stand](assets/gallery-corset.webp) | ![Wooden lantern post](assets/gallery-lantern.webp) |

## Install

Download an archive from the [releases page](https://github.com/PavolUlicny/rasterminal/releases), unpack it and run `./rasterminal model.glb` in its folder. There is nothing else to install, except that the GPU backend on Linux needs a Vulkan driver and loader.

| System | Architectures | Needs |
| --- | --- | --- |
| Linux | x86-64, arm64 | glibc 2.28 or newer, such as Debian 10 or Ubuntu 20.04 |
| macOS | arm64, x86-64 | macOS 13.3 or newer |
| Windows | x86-64 | Windows 10 or newer |

The macOS binaries are not notarized. If macOS blocks one, run `xattr -d com.apple.quarantine rasterminal`.

To build from source you need CMake 3.22 and GCC 11 or Clang 16, or newer versions:

```sh
git clone https://github.com/PavolUlicny/rasterminal.git
cd rasterminal
cmake -B build
cmake --build build -j 8
```

[Building](docs/building.md) covers Windows, offline builds and all options.

## Use

```sh
rasterminal model.glb                                # view a model
rasterminal models/                                  # view a directory, [ and ] switch files
rasterminal --shadows --ground --ao model.fbx        # turn on the slower effects
rasterminal --environment studio.hdr model.glb       # light it with your own HDRI
rasterminal -o out.png --size 1920x1080 model.glb    # render a PNG and exit
rasterminal -o 'frame_{frame:4}.png' model.glb       # render the animation
rasterminal --info model.glb                         # print what the file holds
```

No model at hand? The [Khronos samples](https://github.com/KhronosGroup/glTF-Sample-Assets) are a good start.

| Key | Action |
| --- | --- |
| Drag, right drag, scroll | Orbit, pan, zoom |
| `M`, `I` | Next style, next inspection view |
| `S` `G` `A` | Shadows, ground, ambient occlusion |
| `Space`, `O` | Play the animation, spin the model |
| `F`, `R` | Frame the scene, reset the camera |
| `Ctrl+P` | Save a screenshot |
| `?`, `Q` | Show every key, quit |

`rasterminal --help` and the man page list every option and key. A [config file](docs/configuration.md) sets your defaults and rebinds keys.

## Terminals

rasterminal asks the terminal what it can show and picks the best of these:

| Kitty graphics | Sixel | Block characters |
| --- | --- | --- |
| ![The helmet in kitty](assets/terminal-kitty.webp) | ![The helmet in xterm with sixel](assets/terminal-sixel.webp) | ![The helmet in block characters](assets/terminal-blocks.webp) |
| Full resolution and color | Full resolution, reduced palette | Up to four pixels per character |
| kitty, Ghostty, WezTerm, Konsole | foot, mlterm, Windows Terminal 1.22, xterm with sixel on | Any terminal with UTF-8 and color |

[Compatibility](docs/compatibility.md) has the details on terminals, tmux, SSH and GPUs.

## Performance

Median time to render one 1920x1080 frame without supersampling and copy it back, on a laptop. "Effects" adds shadows, the ground and ambient occlusion.

| Model | RTX 4060 Laptop | Radeon 780M, integrated | Ryzen 7 8845HS, CPU only |
| --- | --- | --- | --- |
| CarConcept, 213k triangles | 1.1 ms | 1.5 ms | 4.2 ms |
| CarConcept, effects | 2.4 ms | 3.3 ms | 17.9 ms |
| Sponza, 262k triangles | 1.0 ms | 1.8 ms | 4.2 ms |
| Sponza, effects | 2.3 ms | 3.3 ms | 17.0 ms |

Measure your own machine with `rasterminal --bench 200 model.glb`. Sending frames to the terminal takes extra time, which `--bench-graphics` reports.

## Documentation

- [Configuration](docs/configuration.md)
- [File formats](docs/formats.md)
- [Compatibility and troubleshooting](docs/compatibility.md)
- [Building](docs/building.md)
- [Architecture](docs/architecture.md)
- [Testing](docs/testing.md)
- [Changelog](CHANGELOG.md)

A desktop window is planned.

## Contributing

> [!IMPORTANT]
> I don't recommend contributing code right now. The code is changing substantially, so a pull request may no longer fit by the time I review it.

Bug reports and ideas are welcome in the [issues](https://github.com/PavolUlicny/rasterminal/issues/new/choose). [CONTRIBUTING.md](CONTRIBUTING.md) has the setup and the rules.

## License

[MIT](LICENSE). The [vendored libraries](vendor/README.md) keep their own licenses, listed in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). [assets/README.md](assets/README.md) credits the models in the pictures.
