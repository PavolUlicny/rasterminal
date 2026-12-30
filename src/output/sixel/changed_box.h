#pragma once

#include "src/output/presenter.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/terminal/cells.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace sixel
{
    // Pixels on the screen from the full picture's corner. `right` and `bottom` are behind the last.
    struct Box
    {
        uint32_t left = 0;
        uint32_t top = 0;
        uint32_t right = 0;
        uint32_t bottom = 0;

        [[nodiscard]] bool empty() const noexcept { return right <= left || bottom <= top; }
        [[nodiscard]] uint32_t width() const noexcept { return right - left; }
        [[nodiscard]] uint32_t height() const noexcept { return bottom - top; }
    };

    // Finds the part of the picture that differs from the one on the screen. Both are background
    // outside of what they show.
    class ChangedBox
    {
      public:
        struct Layout
        {
            output::PixelSize full;     // the picture on the screen
            uint32_t pixel = 1;         // pixels of the screen one of the image covers along a side
            terminal::CellMetrics cell; // both sides at least 1
        };

        // The box to draw for `image`, which is then what the screen shows. It starts at a cell and at
        // a pixel of the image, and is a multiple of six rows high.
        [[nodiscard]] Box next(
            const render::Image &image,
            std::optional<uint32_t> background,
            const Layout &layout,
            platform::ThreadPool *pool
        );

        // The screen shows something else.
        void forget() noexcept { m_shown.reset(); }

      private:
        struct Shown
        {
            uint32_t background;
            Box box;
        };
        std::optional<Shown> m_shown;
        std::vector<Box> m_parts;
    };
} // namespace sixel
