#pragma once

// The renderer behind one interface. Two implementations, built in lockstep: the CPU backend in
// src/render/cpu and the GPU backend in src/render/gpu. Both render the same image except where
// their arithmetic differs: coverage on triangle edges, texture filtering precision and anisotropic
// filtering, the GPU's half-float targets and transparent nodes, FMA contraction and transcendental
// precision, and depth precision on near-coplanar surfaces.

#include "src/frame/frame_desc.h"
#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/prep/prepared_scene.h"
#include "src/render/image.h"

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace platform
{
    class ThreadPool;
}

namespace render
{
    enum class BackendKind : uint8_t
    {
        Cpu,
        Gpu,
    };

    // The kind as --backend spells it.
    [[nodiscard]] constexpr std::string_view backend_name(BackendKind kind) noexcept
    {
        return kind == BackendKind::Gpu ? "gpu" : "cpu";
    }

    // The opaque surface under an output pixel in the last rendered frame. Transparent surfaces
    // are not in the visibility buffer, so a hit names what lies behind glass.
    struct Hit
    {
        uint32_t draw = 0;      // frame::FrameDesc::draws
        uint32_t instance = 0;  // frame::FrameDesc::instances
        uint32_t primitive = 0; // triangle, point or segment within the draw's primitive
        uint32_t node = 0;      // scene node
        uint32_t material = 0;  // prep::PreparedScene::materials
    };

    struct Limits
    {
        uint32_t max_dimension = 0; // largest render width or height
        // Bytes all render targets of a frame may use together, and what they take per render pixel
        // with the look asked about. The app picks the largest supersample factor that fits both.
        uint64_t target_budget = 0;
        uint32_t target_bytes_per_pixel = 0;
        // What the GPU backend's targets take now, which target_budget does not leave out, since the
        // next frame reuses or replaces them; 0 on the CPU backend.
        uint64_t target_bytes = 0;
        uint32_t max_supersample = 1; // the largest FrameDesc::view supersample factor
        // Largest render width times height, from buffers that hold a word or more per render
        // pixel and must fit one device buffer.
        uint64_t max_render_pixels = UINT64_MAX;
    };

    struct Info
    {
        BackendKind kind = BackendKind::Cpu;
        std::string device;    // "<GPU name> (<API>)", or the CPU level in use ("AVX2", "NEON")
        uint32_t threads = 0;  // CPU workers; 0 on the GPU backend
        bool software = false; // a GPU backend on a CPU-type device (lavapipe)
    };

    struct PassTime
    {
        const char *pass = ""; // static name
        double ms = 0.0;
    };

    // Stage times of the last frame, for the bench and the stats. GPU pass times come from
    // timestamps and are empty when the device has none.
    struct FrameStats
    {
        double render_ms = 0.0;
        double readback_ms = 0.0; // 0 on the CPU backend
        std::vector<PassTime> passes;
        // The GPU transparency pool; 0 on the CPU backend. Strips is 0 when the transparent
        // passes ran over the whole frame.
        uint32_t strips = 0;
        uint32_t pool_growths = 0;
        uint64_t transparent_nodes = 0; // the fragments' nodes, over all strips
        // GPU pipelines the frame needed that no ready() had asked for.
        size_t new_pipelines = 0;
        // One row's transparent fragments overflowed their capped storage, the GPU's pool or a
        // CPU thread's arena, and the frame dropped some.
        bool truncated = false;
    };

    // The GPU device stopped working (VK_ERROR_DEVICE_LOST). The backend that threw it throws it
    // again from every later upload, render, id_at and depth_at, and is safe to destroy. The app
    // reloads the scene into a new device, or into the CPU backend after a second loss.
    class DeviceLost : public std::runtime_error
    {
      public:
        using std::runtime_error::runtime_error;
    };

    class Backend
    {
      public:
        virtual ~Backend() = default;

        Backend(const Backend &) = delete;
        Backend &operator=(const Backend &) = delete;
        Backend(Backend &&) = delete;
        Backend &operator=(Backend &&) = delete;

        // Replaces the scene. A backend may render from `scene` in place, so the caller keeps it
        // alive and unchanged, but for release_uploaded, until the next upload or the backend's
        // destruction. Throws std::logic_error for a released scene, and DeviceLost.
        virtual void upload(const prep::PreparedScene &scene, platform::Progress &progress) = 0;

        // Frees what the last upload copied out of `scene`, that scene, and neither this backend
        // nor frame reads afterwards. Every primitive keeps its vertex count, bounds, materials,
        // joint sets and morph targets; materials, environments without their texels, notes and the
        // metadata stay.
        virtual void release_uploaded(prep::PreparedScene &scene) = 0;

        // Starts compiling what rendering `frame` needs that is not compiled yet, waits up to
        // `wait` for it and returns whether it is done. render waits for as long as it takes, so
        // this is for a caller with something else to show meanwhile. Throws DeviceLost.
        [[nodiscard]] virtual bool ready(const frame::FrameDesc & /*frame*/, std::chrono::milliseconds /*wait*/)
        {
            return true;
        }
        // Whether something a ready() asked for is still compiling.
        [[nodiscard]] virtual bool compiling() { return false; }

        // Draws one frame at frame.view's render size, which is within limits(). Throws
        // DeviceLost.
        virtual const Image &render(const frame::FrameDesc &frame) = 0;

        // Frees the storage sized to the frames rendered so far, which otherwise keeps the largest
        // one's size, so that a large frame such as a screenshot's leaves no memory behind. The
        // next render allocates again at its own size. Ends the last frame: its image is gone and
        // nothing is hit.
        virtual void release_targets() = 0;

        // About the last frame rendered since the last upload, in output pixels: before one,
        // nothing is hit. depth_at is the distance from the eye along the view ray in world
        // units, infinity where nothing was hit. A backend may answer from that frame's
        // FrameDesc, so the caller keeps it alive and unchanged until the next render. Both throw
        // DeviceLost.
        [[nodiscard]] virtual std::optional<Hit> id_at(uint32_t x, uint32_t y) const = 0;
        [[nodiscard]] virtual float depth_at(uint32_t x, uint32_t y) const = 0;

        // Shadow maps and the scene count against the budget as they are now, so ask before each frame.
        [[nodiscard]] virtual Limits limits(const frame::Look &look) const = 0;
        [[nodiscard]] virtual Info info() const = 0;
        [[nodiscard]] virtual const FrameStats &stats() const = 0;
        // What the last upload changed to fit the device, such as textures at a smaller size.
        // The app shows them with the scene's load notes.
        [[nodiscard]] virtual std::span<const std::string> upload_notes() const = 0;

      protected:
        Backend() = default;
    };

    // A level of the CPU backend by name: one Info::device gives, or `baseline` for the lowest
    // that uses the CPU's vectors. Empty asks for the best level the CPU runs.
    struct CpuIsa
    {
        std::string_view name;

        static const CpuIsa Best;
        static const CpuIsa Baseline;
    };
    inline constexpr CpuIsa CpuIsa::Best{ .name = "" };
    inline constexpr CpuIsa CpuIsa::Baseline{ .name = "baseline" };

    struct CpuOptions
    {
        CpuIsa isa = CpuIsa::Best;
    };

    // RASTERMINAL_CPU_ISA names the level when `options` asks for the best one. Fails, naming the
    // value, for a level the build does not have or the CPU does not run.
    [[nodiscard]] platform::Expected<std::unique_ptr<Backend>, std::string>
    create_cpu_backend(platform::ThreadPool &pool, const CpuOptions &options);

    struct GpuOptions
    {
        // --gpu: a device index, or a substring of its name. Empty picks the first hardware
        // device; CPU-type devices (lavapipe) are used only when named.
        std::string device;
        bool validation = false; // --gpu-validation
        // Receives validation messages, from any thread; empty writes them to stderr. Messages
        // also arrive when the validation layer was enabled from the environment.
        std::function<void(std::string_view)> on_message;
    };

    // Why the GPU backend is not available: shown in the HUD when --backend auto falls back to
    // the CPU, printed as an error with --backend gpu.
    struct FallbackReason
    {
        std::string message;
        std::vector<std::string> devices; // every device found, in the --gpu index order
        // --gpu names no device. This is a mistake in the options, not a missing capability, so
        // --backend auto does not fall back over it.
        bool unmatched = false;
    };

    // `devices` from a FallbackReason, which is not empty, as lines of text without a final
    // newline: a heading and one indented line per device.
    [[nodiscard]] std::string device_listing(const std::vector<std::string> &devices);

    // Safe to call on the device job's thread while the load job runs. Fails without
    // RASTERMINAL_GPU in the build, with the build option named in the reason, and for a test hook
    // variable that does not parse (docs/testing.md), naming it and its value.
    [[nodiscard]] platform::Expected<std::unique_ptr<Backend>, FallbackReason>
    create_gpu_backend(const GpuOptions &options);
} // namespace render
