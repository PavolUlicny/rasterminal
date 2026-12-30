#include "src/output/kitty/few_colors.h"

#include "src/output/kitty/png_encoder.h"
#include "src/output/palette/map.h"
#include "src/output/palette/palette.h"
#include "src/output/palette/tracker.h"
#include "src/output/parallel.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/terminal/cielab.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace kitty
{
    FewColors::FewColors(platform::ThreadPool *pool)
        : m_pool(pool), m_tracker(srgb8_from_cielab), m_mapper(output::detail::slot_count(pool))
    {
    }

    IndexedImage FewColors::moving(const render::Image &image)
    {
        const palette::Palette &colors =
            m_tracker.follow(image, palette::find_background(image), palette::MAX_COLORS, m_pool);
        return map(image, colors, m_tracker.fits_next());
    }

    IndexedImage FewColors::still(const render::Image &image)
    {
        const palette::Palette &colors =
            m_tracker.still(image, palette::find_background(image), palette::MAX_COLORS, m_pool);
        return map(image, colors, false);
    }

    IndexedImage FewColors::map(const render::Image &image, const palette::Palette &colors, bool late)
    {
        m_mapper.use(colors);
        uint8_t *const indices = m_indices.reserve(size_t{ image.width } * image.height);
        // Fixed, since the numbers depend on where an area starts.
        constexpr uint32_t ROWS = 32;
        // The fit takes longest, so it goes first.
        const size_t first = late ? 1 : 0;
        output::detail::for_ranges(
            m_pool, first + ((image.height + ROWS - 1) / ROWS), 1,
            [&](size_t part, size_t /*end*/, size_t slot)
            {
                if (part < first)
                {
                    m_tracker.fit_next(image);
                    return;
                }
                const uint32_t y = static_cast<uint32_t>(part - first) * ROWS;
                const palette::Area area{ .y = y, .width = image.width, .height = std::min(ROWS, image.height - y) };
                m_mapper.map(image, area, {}, indices + (size_t{ y } * image.width), nullptr, slot);
            }
        );
        return { .width = image.width, .height = image.height, .indices = indices, .colors = colors.colors };
    }
} // namespace kitty
