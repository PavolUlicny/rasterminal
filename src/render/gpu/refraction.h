#pragma once

// The refraction backdrop on the GPU (src/render/shaders/refraction.slang): in frames where a
// transmission node refracts, the resolve pass composites what lies behind each pixel's first
// refracting node into level 0 of a mip chain, with the depth of its nearest content, and the mip
// passes blur it level by level for post to sample. One storage buffer at BACKDROP_BINDING holds
// the per-frame block, the levels and the depths, sized to the render capacity and allocated only
// for scenes that can refract.

#include "src/prep/material.h"
#include "src/render/backdrop.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/post.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace frame
{
    struct FrameDesc;
} // namespace frame

namespace render::gpu
{
    inline constexpr uint32_t BACKDROP_BINDING = 29;

    // The per-frame block at the start of the buffer: backdrop_frame.slang's BackdropFrame, then
    // the levels. The texels follow it.
    struct BackdropBlock
    {
        std::array<float, 4> terms{}; // BackdropGuard's
        float eps_scale = 0.0f;
        float eps_offset = 0.0f;
        float width_scale = 0.0f;
        uint32_t r_min = 256;
        uint32_t chain_top = 0;
        uint32_t built_top = 0;
        uint32_t empty_lists = 0;
        uint32_t depth_stride = 0; // render pixels
        uint32_t depth_base = 0;   // bytes
        std::array<uint32_t, 3> unused{};
        std::array<BackdropLevel, BACKDROP_MAX_LEVELS> levels{};
    };
    static_assert(sizeof(BackdropBlock) == 320 && offsetof(BackdropBlock, levels) == 64);

    class Refraction
    {
      public:
        explicit Refraction(Device &device);
        ~Refraction();

        Refraction(const Refraction &) = delete;
        Refraction &operator=(const Refraction &) = delete;
        Refraction(Refraction &&) = delete;
        Refraction &operator=(Refraction &&) = delete;

        // The uploaded scene's transmission. Call after release.
        void set_scene(const prep::TransmissionFacts &facts);
        // Frees the buffer. Call when the scene changes and when the targets are released.
        void release();

        [[nodiscard]] uint32_t bytes_per_pixel() const;
        // Device memory of the buffer.
        [[nodiscard]] uint64_t bytes() const;
        // The most render pixels whose backdrop fits one buffer of `max_buffer_bytes`, which
        // shader byte offsets also keep below 4 GiB.
        [[nodiscard]] static uint64_t max_render_pixels(uint64_t max_buffer_bytes);

        // Starts compiling what `frame` runs when a node of it can refract, and returns whether one can.
        bool compile(const frame::FrameDesc &frame);

        // Whether a node of `frame` can refract at its render size, for a frame that shades blend
        // draws in the PBR style. Then the buffer grows to the render capacity, or to the frame's
        // size where the capacity's would not fit one buffer, and the frame's block goes out with
        // the next execute, the resolve keeping the lists.
        [[nodiscard]] bool prepare(const frame::FrameDesc &frame, uint32_t capacity_width, uint32_t capacity_height);
        // Strips empty each list in the resolve, since post walks them again from a new append.
        // Takes effect from the next resolve pass.
        void set_empty_lists(bool empty);

        // The resolve over `frame`'s render rows, after their transparent append. `depth` is the
        // opaque depth target, read through its bindless slot.
        [[nodiscard]] Pass resolve_pass(const PostFrame &frame, TextureHandle depth);
        // The mip passes, after every row's resolve.
        void append_mips(std::vector<Pass> &passes);
        [[nodiscard]] BufferHandle buffer() const { return m_buffer; }

      private:
        // Creates each the first time.
        [[nodiscard]] PipelineHandle resolve_pipeline();
        [[nodiscard]] PipelineHandle mip_pipeline();

        Device *m_device;
        PipelineHandle m_resolve;
        PipelineHandle m_mip;
        prep::TransmissionFacts m_facts;

        BufferHandle m_buffer;
        uint64_t m_bytes = 0;
        uint32_t m_capacity_width = 0; // render pixels
        uint32_t m_capacity_height = 0;
        uint32_t m_capacity_levels = 0; // levels the buffer has room for

        BackdropBlock m_block;      // the prepared frame's
        bool m_block_dirty = false; // m_block differs from the buffer's
    };
} // namespace render::gpu
