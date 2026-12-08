#pragma once

// The post pass of PLAN 5.9 on the GPU: tone mapping, the composite over the background and the
// 8-bit encode of every render pixel, from the radiance target into the packed pixel image the
// readback copies.

#include "src/render/background.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/layer.h"

#include <cstdint>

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
        const UploadedEnvironment *uploaded = nullptr;
        TextureHandle radiance;
        TextureHandle pixels;
    };

    class Post
    {
      public:
        explicit Post(Device &device);

        // The pass for `frame`.
        [[nodiscard]] Pass pass(const PostFrame &frame) const;

      private:
        PipelineHandle m_pipeline;
    };
} // namespace render::gpu
