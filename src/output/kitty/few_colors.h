#pragma once

#include "src/output/buffer.h"
#include "src/output/kitty/png_encoder.h"
#include "src/output/palette/map.h"
#include "src/output/palette/palette.h"
#include "src/output/palette/tracker.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"

namespace kitty
{
    // Pictures in at most 255 colors that follow what they show. Alpha is ignored.
    class FewColors
    {
      public:
        explicit FewColors(platform::ThreadPool *pool);

        // Both are valid until the next call. The image must not be empty.
        // Of a moving picture, whose colors come from the one before it.
        [[nodiscard]] IndexedImage moving(const render::Image &image);
        // Of one that stays, with colors of its own.
        [[nodiscard]] IndexedImage still(const render::Image &image);

      private:
        // With `late` the colors of the next moving picture are fitted meanwhile.
        [[nodiscard]] IndexedImage map(const render::Image &image, const palette::Palette &colors, bool late);

        platform::ThreadPool *m_pool;
        palette::Tracker m_tracker;
        palette::Mapper m_mapper;
        output::detail::ByteBuffer m_indices;
    };
} // namespace kitty
