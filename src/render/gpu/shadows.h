#pragma once

// The shadow maps on the GPU: per slot of FrameDesc::shadow_maps a depth image, a 2D array of one
// layer or of six cube faces in +X -X +Y -Y +Z -Z order, rendered from the visibility pass's opaque
// and masked draws without culling, except those with frame::CasterFaces of their own, kept while the frame leaves it
// valid, and the per-map records shading looks the maps up with.

#include "src/frame/frame_desc.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/visibility.h"

#include <array>
#include <cstdint>
#include <vector>

namespace render::gpu
{
    // The map records shade.slang reads, in FrameDesc::shadow_maps order.
    inline constexpr uint32_t SHADOW_MAPS_BINDING = 19;
    inline constexpr const char *SHADOW_MAPS_PASS = "shadow maps";

    class Shadows
    {
      public:
        // Creates the sampler at SHADOW_MAP_SAMPLER; the map pipelines are created with the first
        // map.
        explicit Shadows(Device &device);
        ~Shadows();

        Shadows(const Shadows &) = delete;
        Shadows &operator=(const Shadows &) = delete;
        Shadows(Shadows &&) = delete;
        Shadows &operator=(Shadows &&) = delete;

        // Frees every map; the next frame with maps renders them all. Call when the scene changes.
        void release();

        // Starts compiling what rendering `frame`'s maps runs.
        void compile(const frame::FrameDesc &frame);

        // Fits the slots to `frame`'s maps, chooses which to render and writes the records. A slot
        // renders when it is new, its map or the textures toggle changed, or the frame's casters
        // did (frame::Dirty::shadow_casters_changed); slots past the frame's maps are freed. Call
        // after the visibility pass's prepare, whose draws the maps raster. Throws
        // std::invalid_argument for more maps than SHADOW_MAP_SLOTS, a map larger than the device
        // allows or a map naming a light the frame does not have.
        void prepare(const frame::FrameDesc &frame, const Visibility &visibility, const Environments &environments);

        // One pass per face of each map prepare chose, each named SHADOW_MAPS_PASS.
        void append_passes(std::vector<Pass> &passes) const;

        [[nodiscard]] uint32_t count() const { return m_count; }
        // The records and every map of the prepared frame, as shading reads them.
        [[nodiscard]] const std::vector<Access> &reads() const { return m_reads; }
        // Device memory of the maps.
        [[nodiscard]] uint64_t bytes() const;

      private:
        struct Slot
        {
            TextureHandle depth;
            frame::ShadowMap map;
            bool textures = true; // frame::Look::textures when rendered
            bool render = false;  // in the prepared frame
        };

        void free(Slot &slot);
        // Creates the pipelines the first time, those of lifted draws once `lifted`.
        void need_pipelines(bool lifted);

        Device *m_device;
        PipelineHandle m_opaque;
        PipelineHandle m_masked;
        std::array<PipelineHandle, 4> m_lifted; // by CasterDraws::lifted_key, created when a map first shows such draws
        BufferHandle m_records;
        std::array<Slot, SHADOW_MAP_SLOTS> m_slots{};

        // The prepared frame.
        uint32_t m_count = 0;
        CasterDraws m_draws;
        vec3 m_eye_from_anchor;
        std::vector<Access> m_reads;
    };
} // namespace render::gpu
