#pragma once

// The post pass of PLAN 5.9 on the GPU: the composite of the transparent fragment lists in frames
// with blend draws, tone mapping, the composite over the background and the 8-bit encode of every
// render pixel, dithered when the look asks, from the radiance target into the packed pixel image
// the readback copies. The pass owns the blue-noise texture at NOISE_SLOT.

#include "src/render/background.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/layer.h"

#include <cstdint>
#include <span>

namespace render::gpu
{
    // The packed RGBA8 pixel image as a storage image.
    inline constexpr uint32_t PIXEL_BINDING = FIRST_STORAGE_IMAGE_BINDING;

    struct PostFrame
    {
        Background background;
        float exposure = 1.0f; // 2^EV
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t environment = 0; // frame::Look::environment
        bool dither = false;      // frame::Look::dither
        const UploadedEnvironment *uploaded = nullptr;
        TextureHandle radiance;
        TextureHandle pixels;
        // The transparent passes' fragment lists (Transparency::lists), for frames with blend
        // draws: the pass composites each pixel's list over the radiance and empties it, over
        // rows [first_row, first_row + rows). Empty for frames without, which cover every row.
        std::span<const Access> lists;
        uint32_t first_row = 0;
        uint32_t rows = 0;
    };

    class Post
    {
      public:
        // Creates the pipelines and uploads the noise.
        explicit Post(Device &device);
        ~Post();

        Post(const Post &) = delete;
        Post &operator=(const Post &) = delete;
        Post(Post &&) = delete;
        Post &operator=(Post &&) = delete;

        // The pass for `frame`.
        [[nodiscard]] Pass pass(const PostFrame &frame) const;

      private:
        Device *m_device;
        PipelineHandle m_pipeline;
        PipelineHandle m_transparent;
        TextureHandle m_noise;
    };
} // namespace render::gpu
