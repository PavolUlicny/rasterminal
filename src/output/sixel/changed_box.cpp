#include "src/output/sixel/changed_box.h"

#include "src/output/palette/pixel.h"
#include "src/output/parallel.h"
#include "src/output/presenter.h"
#include "src/output/sixel/sixel.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>

namespace sixel
{
    namespace
    {
        // A box with more of the picture than this saves too little to depend on the last frame.
        constexpr double WHOLE = 0.9;
        // Rows that are looked at together. The box does not depend on it.
        constexpr size_t ROWS = 32;

        Box around(const Box &x, const Box &y) noexcept
        {
            if (x.empty() || y.empty())
            {
                return x.empty() ? y : x;
            }
            return { .left = std::min(x.left, y.left),
                     .top = std::min(x.top, y.top),
                     .right = std::max(x.right, y.right),
                     .bottom = std::max(x.bottom, y.bottom) };
        }

        uint32_t down(uint32_t value, uint32_t step) noexcept
        {
            return value / step * step;
        }
        uint32_t up(uint32_t value, uint32_t step) noexcept
        {
            return down(value + step - 1, step);
        }

        // What of the rows is not background, in the image's pixels.
        Box find_in(const render::Image &image, uint32_t background, uint32_t begin, uint32_t end) noexcept
        {
            const palette::OtherPixels others(background);
            Box box{ .left = image.width, .top = end, .right = 0, .bottom = begin };
            for (uint32_t y = begin; y < end; y++)
            {
                const uint8_t *row = image.row(y);
                const auto left = static_cast<uint32_t>(others.first(row, 0, image.width));
                if (left == image.width)
                {
                    continue;
                }
                box.left = std::min(box.left, left);
                box.right = static_cast<uint32_t>(others.last(row, std::max(left, box.right), image.width));
                box.top = std::min(box.top, y);
                box.bottom = y + 1;
            }
            return box;
        }

        // Moves the edges out to where a box may start and end.
        Box align(Box box, const ChangedBox::Layout &layout) noexcept
        {
            const uint32_t columns = std::lcm(layout.cell.width, layout.pixel);
            const uint32_t rows = std::lcm(layout.cell.height, layout.pixel);
            const uint32_t height = std::lcm(rows, BAND_ROWS);
            const output::PixelSize full = layout.full;
            box.left = down(box.left, columns);
            box.right = std::min(full.width, up(box.right, columns));
            const uint32_t top = down(box.top, rows);
            box.bottom = top + up(box.bottom - top, height);
            box.top = top;
            if (box.bottom >= full.height)
            {
                // The picture is a multiple of six rows high, so from here the rest of it is too.
                box.top = down(top, height);
                box.bottom = full.height;
            }
            return box;
        }
    } // namespace

    Box ChangedBox::next(
        const render::Image &image, std::optional<uint32_t> background, const Layout &layout, platform::ThreadPool *pool
    )
    {
        const output::PixelSize full = layout.full;
        const Box whole{ .left = 0, .top = 0, .right = full.width, .bottom = full.height };
        if (!background)
        {
            m_shown.reset();
            return whole;
        }
        m_parts.assign((size_t{ image.height } + ROWS - 1) / ROWS, {});
        output::detail::for_ranges(
            pool, image.height, ROWS,
            [&](size_t begin, size_t end, size_t /*slot*/) {
                m_parts[begin / ROWS] =
                    find_in(image, *background, static_cast<uint32_t>(begin), static_cast<uint32_t>(end));
            }
        );
        Box box = std::accumulate(m_parts.begin(), m_parts.end(), Box{}, around);
        box = { .left = box.left * layout.pixel,
                .top = box.top * layout.pixel,
                .right = std::min(full.width, box.right * layout.pixel),
                .bottom = std::min(full.height, box.bottom * layout.pixel) };

        const std::optional<Shown> before = m_shown;
        m_shown = { .background = *background, .box = box };
        if (!before || before->background != *background)
        {
            return whole;
        }
        Box changed = around(box, before->box);
        if (changed.empty())
        {
            changed = { .left = 0, .top = 0, .right = 1, .bottom = 1 }; // a frame is never without an image
        }
        changed = align(changed, layout);
        const double share =
            static_cast<double>(changed.width()) * changed.height() / (static_cast<double>(full.width) * full.height);
        return share > WHOLE ? whole : changed;
    }
} // namespace sixel
