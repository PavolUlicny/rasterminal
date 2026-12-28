#pragma once

// Ambient occlusion on the GPU: after the visibility raster, a prepass writes each covered pixel's
// view-space normal, the GTAO main pass its raw visibility from the depth target and those normals,
// and a denoise pass the visibility shading reads. The targets, the frame values and the noise
// table exist only while frames run AO; a frame without AO, or with nothing in the raster, frees
// them.

#include "src/frame/frame_desc.h"
#include "src/platform/expected.h"
#include "src/render/ao.h"
#include "src/render/backend.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/gpu/transparency.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace render::gpu
{
    // Set 0 bindings of ao.slang; shade.slang reads AO_BINDING.
    inline constexpr uint32_t AO_DATA_BINDING = 23;
    inline constexpr uint32_t AO_NORMAL_BINDING = FIRST_STORAGE_IMAGE_BINDING + 3;
    inline constexpr uint32_t AO_RAW_BINDING = FIRST_STORAGE_IMAGE_BINDING + 4;
    inline constexpr uint32_t AO_BINDING = FIRST_STORAGE_IMAGE_BINDING + 5;
    // Per render pixel while AO runs: the packed normal, the raw and the denoised visibility.
    inline constexpr uint32_t AO_BYTES_PER_PIXEL = 4 + 1 + 1;

    // Slices per pixel and steps per side of a slice in the main pass.
    struct AoCounts
    {
        uint32_t slices = AO_SLICES;
        uint32_t steps = AO_STEPS;
    };

    // The last AO frame's raw and denoised codes, rows packed tightly, for tests and the quality
    // measurements. Empty after a frame without AO.
    struct AoReport
    {
        uint32_t width = 0;
        uint32_t height = 0;
        std::vector<uint8_t> raw;
        std::vector<uint8_t> final;
    };

    struct AoOptions
    {
        AoCounts counts;
        AoReport *report = nullptr; // written after each frame when set
    };

    // create_gpu_backend with `transparency` and `ao` in place of the defaults.
    [[nodiscard]] platform::Expected<std::unique_ptr<Backend>, FallbackReason>
    create_gpu_backend(const GpuOptions &options, const TransparencyOptions &transparency, const AoOptions &ao);

    // What the prepass reads besides the frame: the visibility pass's tables and id target.
    struct AoInputs
    {
        // Something in the frame reads AO: surfaces of the PBR style or the Solid style's studio
        // lighting, or the ground catcher.
        bool needed = true;
        const SceneGeometry *geometry = nullptr;
        BufferHandle instances;
        BufferHandle draws;
        BufferHandle instance_draws;
        TextureHandle ids;
        TextureHandle depth;
    };

    class Ao
    {
      public:
        Ao(Device &device, const AoOptions &options);
        ~Ao();

        Ao(const Ao &) = delete;
        Ao &operator=(const Ao &) = delete;
        Ao(Ao &&) = delete;
        Ao &operator=(Ao &&) = delete;

        // Whether `frame` runs AO: something needs it, the look asks for it, the radius is positive
        // and the raster draws something.
        [[nodiscard]] static bool runs(const frame::FrameDesc &frame, bool needed);
        // Starts compiling what a frame of `look` that runs AO runs.
        void compile(const frame::Look &look);

        // Returns whether `frame` runs AO. When it does, writes the frame's values and binds what
        // the passes read, creating the targets at the render size; otherwise frees everything. The
        // prepass reads the scene buffers at the bindings the shading pass's prepare sets.
        bool prepare(const frame::FrameDesc &frame, const AoInputs &inputs);

        // The prepared frame's passes, and the copies the report reads when one is set.
        void append_passes(std::vector<Pass> &passes) const;

        // Fills the report from the last execute's copies; call after a frame that ran AO, or
        // with `ran` false to empty it.
        void report(bool ran) const;

        // The denoised visibility shading reads.
        [[nodiscard]] TextureHandle result() const { return m_final; }
        [[nodiscard]] uint64_t bytes() const;

        // Frees the targets and buffers; the next frame that runs AO creates them again.
        void release();

      private:
        void create_targets(uint32_t width, uint32_t height);

        Device *m_device;
        AoOptions m_options;
        // Created on the first AO frame, the prepass once per value of frame::Look::flat_shading.
        std::array<PipelineHandle, 2> m_prepass;
        PipelineHandle m_main;
        PipelineHandle m_denoise;

        TextureHandle m_normals;
        TextureHandle m_raw;
        TextureHandle m_final;
        BufferHandle m_data;     // an AoFrame, then the table
        BufferHandle m_readback; // raw then final codes, with a report only
        uint32_t m_width = 0;
        uint32_t m_height = 0;

        TextureHandle m_depth;     // the prepared frame's visibility depth
        PipelineHandle m_prepared; // the prepared frame's prepass
        std::vector<Access> m_prepass_reads;
    };
} // namespace render::gpu
