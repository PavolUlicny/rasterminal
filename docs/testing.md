# Testing

```sh
cmake --build build --target check -j 8
```

This builds and runs the whole suite. Run `ctest --test-dir build --output-on-failure` to repeat it without building. With Visual Studio, add `--config Release` to the build and `-C Release` to ctest.

The parity, headless and interactive tests need Python 3.10 or newer.

## GPU tests

GPU tests use the first device and skip when there is none. Set `RASTERMINAL_REQUIRE_GPU=1` to make them fail instead, and `RASTERMINAL_GPU_DEVICE=DEVICE` to choose a device, with the values `--gpu` takes.

### Vulkan

Run them with the Khronos validation layer. Any message fails the test.

```sh
export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
export VK_KHRONOS_VALIDATION_VALIDATE_SYNC=true
ctest --test-dir build --output-on-failure
RASTERMINAL_GPU_VULKAN_FALLBACKS=1 ctest --test-dir build --output-on-failure
```

The second run takes the code paths of older drivers.

Without a GPU, use Mesa's lavapipe, as CI does. Point `VK_DRIVER_FILES` at its ICD file. An elevated Windows process ignores that variable, so add the path as a `REG_DWORD` of 0 under `HKLM\SOFTWARE\Khronos\Vulkan\Drivers` there.

### Metal

```sh
export MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=assert
export MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_TEXTURE_USAGE=1
export MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1
ctest --test-dir build --output-on-failure
RASTERMINAL_GPU_METAL_RESIDENCY=fallback ctest --test-dir build --output-on-failure
```

The second run takes the path of macOS 14 and older.

CI's Macs have a virtual GPU that supports only the API validation and hides missing fences. Run changes to the Metal code on a real Mac, and check fence changes in `src/render/gpu/metal/passes.mm` by reading them too. The tests do not catch every missing one.

To test Vulkan on a Mac, install a Vulkan loader and KosmicKrisp, point `VK_DRIVER_FILES` at its ICD file and set `RASTERMINAL_GPU_DEVICE=vulkan`.

## Parity

The parity check renders a set of scenes on the CPU and the GPU and compares the images. The CPU images are also compared with the references in `tests/reference/`. Build the tests first, since they include `rasterminal_compare`.

```sh
python3 tools/fetch_scenes.py --set ci
python3 tools/parity.py --rasterminal build/rasterminal --compare build/rasterminal_compare \
  --set ci --backends cpu,gpu:0 --out parity
```

The report is `parity/report.md`, and `parity/diff` has the difference images. The limits are CIE76 color differences:

| Comparison | Mean | 99th percentile | Pixels above 20 |
| --- | --- | --- | --- |
| CPU and GPU | 0.2 | 2.0 | 0.03% |
| CPU and reference | 0.3 | 3.0 | 0.05% |

When a change is meant to alter the image, update the references. This needs all scenes, a Release build with `-DRASTERMINAL_PORTABLE=ON` and an AVX2 CPU:

```sh
python3 tools/fetch_scenes.py
python3 tools/parity.py --rasterminal build/rasterminal --compare build/rasterminal_compare \
  --backends cpu --out parity --update-references
```

Look at every changed image before you commit it.

## Sanitizers

Pass the flags through `CFLAGS`, `CXXFLAGS` and `LDFLAGS` when configuring, and through `OBJCXXFLAGS` too on a Mac. With ASan and the Vulkan validation layer, set `LSAN_OPTIONS=suppressions=$PWD/tests/lsan-vulkan.supp`.

## Environment variables

| Variable | Effect |
| --- | --- |
| `RASTERMINAL_CPU_ISA=LEVEL` | Runs the CPU backend at this level: a name that `--bench` prints, `baseline` for the lowest with vectors, or `plain` where the build has it. |
| `RASTERMINAL_REQUIRE_GPU=1` | Fails GPU tests when there is no device. |
| `RASTERMINAL_GPU_DEVICE=DEVICE` | Chooses the test device, with the values `--gpu` takes. |
| `RASTERMINAL_GPU_VULKAN_FALLBACKS=1` | Acts like a driver without dynamic rendering, geometry shaders, 32-bit draw indices and multi-draw indirect. |
| `RASTERMINAL_GPU_METAL_RESIDENCY=fallback` | Acts like a system without residency sets. |
| `RASTERMINAL_GPU_HIDE_METAL=1` | Lists only Vulkan devices. |
| `RASTERMINAL_GPU_COMPILE_DELAY=MS` | Makes every GPU pipeline take this much longer to compile, so looks stay unfinished for a while. |
| `RASTERMINAL_GPU_LOSE_AFTER=N` | Pretends to lose the device after N frames. |
| `RASTERMINAL_GPU_LOSE_AFTER_UPLOADS=N` | Pretends to lose it after N scene uploads. |
| `RASTERMINAL_GPU_MEMORY_BUDGET=BYTES` | Lowers the GPU memory budget, so textures shrink to fit. |
| `RASTERMINAL_GPU_POOL_LIMIT=BYTES` | Caps transparency memory, so frames render in strips. |
| `RASTERMINAL_OUTPUT_LOG=FILE` | Logs what the viewer sends to the terminal, when it answers and what follows from that for the frame rate and quality. Attach it to a report about choppy or blurry motion. |
| `RASTERMINAL_LOCAL_MODELS=DIR` | Has the `local` scenes of the manifest. |
