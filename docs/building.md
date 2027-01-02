# Building

You need CMake 3.22 or newer, a C++20 compiler and a C compiler. GCC 11, Clang 16 and newer versions work, and so do current AppleClang, clang-cl and MinGW-w64. MSVC's `cl.exe` does not. With GCC, the tests need version 13. All libraries are in the repository.

```sh
cmake -B build
cmake --build build -j 8
./build/rasterminal --version
```

This tunes the binary for your machine. Pass `-DRASTERMINAL_PORTABLE=ON` for one that runs elsewhere.

## Options

| CMake option | Default | Effect |
| --- | --- | --- |
| `RASTERMINAL_GPU` | `ON` | Builds the GPU backend. 32-bit builds never have it. |
| `RASTERMINAL_PORTABLE` | `OFF` | Leaves out `-march=native`. On x86 the binary picks SSE2, SSE4 or AVX2 at startup. |
| `RASTERMINAL_STATIC_LIBSTDCXX` | `OFF` | Links libstdc++ and libgcc statically on Linux. |
| `RASTERMINAL_BUILD_TESTS` | `ON` | Adds the test targets. |
| `RASTERMINAL_CPU_ALL_LEVELS` | `OFF` | For tests. Compiles every CPU level, and needs `RASTERMINAL_PORTABLE=ON`. |
| `RASTERMINAL_SLANGC` | found or downloaded | Path to slangc. |
| `RASTERMINAL_REQUIRE_METALLIB` | `OFF` | Fails without Apple's Metal compiler. |

The presets `release`, `portable`, `dist`, `debug`, `reldbg`, `clang` and `windows` combine them:

```sh
cmake --preset release
cmake --build --preset release -j 8
ctest --preset release
```

`dist` is a portable build with static libstdc++, as in the releases.

## Shader compiler

The GPU backend's shaders need [slangc](https://shader-slang.org/) 2026.24.2, exactly. CMake downloads 25 to 65 MB, depending on the system, into the build directory and checks its SHA-256.

To build offline or share one copy between build directories, unpack that release yourself. Then put `slangc` on `PATH`, set `SLANG_DIR`, or pass `-DRASTERMINAL_SLANGC=/path/to/slangc`. On musl systems such as Alpine it needs the `gcompat` and `libstdc++` packages.

`-DRASTERMINAL_GPU=OFF` builds the CPU backend alone, without slangc. Systems other than Linux, macOS and Windows on x86-64 or arm64 need it, because slangc has no release for them.

## macOS

Building needs macOS 13.3 or newer. On Apple silicon, install Xcode's Metal compiler to compile the shaders ahead of time. In Xcode 26 and later it is a separate download:

```sh
xcodebuild -downloadComponent MetalToolchain
```

Without it, macOS compiles each shader on first use, and the first start is slower. After installing it, run `cmake -U RASTERMINAL_METALLIB build` so CMake looks again.

x86-64 builds have Vulkan but not Metal. Universal builds need `-DRASTERMINAL_GPU=OFF`.

## Windows

Install Visual Studio with "C++ Clang Compiler for Windows" and "MSBuild support for LLVM (clang-cl) toolset":

```powershell
cmake -B build -T ClangCL
cmake --build build --config Release -j 8
```

This builds only the program. To build and run the tests too:

```powershell
cmake --build build --config Release --target check -j 8
```

With Ninja, use a Developer PowerShell and replace `-T ClangCL` with `-G Ninja -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl`.

With MinGW-w64, pass `-DCMAKE_EXE_LINKER_FLAGS=-static`, or keep its runtime DLLs next to the binary.

## Install

```sh
sudo cmake --install build
sudo cmake --build build --target uninstall
```

This installs the binary, the man page, the README and the licenses to `/usr/local`. For another place, add `--prefix ~/.local` to the install and leave out `sudo` in both commands.

`uninstall` removes the latest install from that build directory. Give it the same `DESTDIR` as the install.

## Release binaries

Linux binaries need a glibc at least as new as the build machine's. Run `tools/build_release_linux.sh` inside the `manylinux_2_28` image to build the release binary. It checks that glibc 2.28 is enough.
