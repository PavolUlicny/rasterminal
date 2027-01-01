#include "src/output/palette/tracker.h"

#include "src/output/palette/fit.h"
#include "src/output/palette/palette.h"
#include "src/output/palette/pixel.h"
#include "src/output/palette/sample.h"
#include "src/output/parallel.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/terminal/cielab.h"
#include "src/terminal/color.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace palette
{
    namespace
    {
        // A picture is another scene when the palette misses it by this many times as much as the last
        // one, and this many dE more.
        constexpr float CUT_FACTOR = 1.5f;
        constexpr float CUT_MORE = 0.5f;

        constexpr int MOVING_PASSES = 5;
        constexpr int STILL_PASSES = 3;
        constexpr size_t ROUNDED = 16; // points of a task

        // For pixels the sample missed, when it found nothing but background.
        constexpr Lab MIDDLE_GRAY = { 50.0f, 0.0f, 0.0f };

        Color color_of(uint32_t pixel) noexcept
        {
            return { static_cast<uint8_t>(red(pixel)), static_cast<uint8_t>(green(pixel)),
                     static_cast<uint8_t>(blue(pixel)) };
        }

        bool same(Lab x, Lab y) noexcept
        {
            return x.L == y.L && x.a == y.a && x.b == y.b;
        }
    } // namespace

    std::optional<uint32_t> find_background(const render::Image &picture) noexcept
    {
        if (picture.width == 0 || picture.height == 0)
        {
            return std::nullopt;
        }
        const uint32_t first = pixel_at(picture.pixels, 0);
        size_t count = 0;
        for (size_t x = 0; x < picture.width; x++)
        {
            count += static_cast<size_t>(pixel_at(picture.pixels, x) == first);
        }
        return count * 2 > picture.width ? std::optional(first) : std::nullopt;
    }

    Palette Tracker::build(const std::vector<Lab> &points, platform::ThreadPool *pool)
    {
        Palette palette;
        palette.background = m_background;
        if (m_background)
        {
            palette.colors.push_back(m_round(cielab_from_srgb8(color_of(*m_background))));
        }
        m_rounded.resize(points.size());
        output::detail::for_ranges(
            pool, points.size(), ROUNDED,
            [&](size_t begin, size_t end, size_t /*slot*/)
            {
                for (size_t i = begin; i < end; i++)
                {
                    if (i >= m_points.size() || !same(m_points[i], points[i]))
                    {
                        m_rounded[i] = m_round(points[i]);
                    }
                }
            }
        );
        for (const Color color : m_rounded)
        {
            const auto begin = palette.colors.begin() + static_cast<std::ptrdiff_t>(palette.first());
            if (std::find(begin, palette.colors.end(), color) == palette.colors.end())
            {
                palette.colors.push_back(color);
            }
        }
        m_points = points;
        if (points.empty())
        {
            palette.colors.push_back(m_round(MIDDLE_GRAY));
        }
        for (size_t i = 0; i < palette.colors.size(); i++)
        {
            const Lab lab = cielab_from_srgb8(palette.colors[i]);
            palette.lab.L[i] = lab.L;
            palette.lab.a[i] = lab.a;
            palette.lab.b[i] = lab.b;
        }
        return palette;
    }

    void Tracker::fit_moving(const render::Image &picture, platform::ThreadPool *pool)
    {
        m_sample.read(picture, m_background, pool);
        m_follower.step(m_sample.cells(), m_count - (m_background ? 1 : 0), MOVING_PASSES, pool);
        m_next = build(m_follower.points(), pool);
    }

    void Tracker::fit_next(const render::Image &picture)
    {
        fit_moving(picture, nullptr);
    }

    // Compares with the last picture, since a scene can be hard to show for as long as it lasts. A
    // palette made from no points has only been for a background.
    bool Tracker::is_cut(const render::Image &picture, platform::ThreadPool *pool)
    {
        const std::optional<float> error = m_sample.error(picture, m_palette, pool);
        if (!error)
        {
            return false;
        }
        const bool cut = m_points.empty() || (m_error && *error > (CUT_FACTOR * *m_error) + CUT_MORE);
        m_error = error;
        return cut;
    }

    const Palette &Tracker::follow(
        const render::Image &picture, std::optional<uint32_t> background, size_t count, platform::ThreadPool *pool
    )
    {
        if (m_late)
        {
            m_palette = std::move(m_next);
        }
        // A late palette has as many colors as the picture before was to have.
        const bool fewer = count < m_count;
        m_count = count;
        const bool appeared = background.has_value() != m_background.has_value();
        const bool other_background = background != m_background;
        m_background = background;
        m_late = !m_fresh && !other_background && !fewer;
        if (!m_fresh && (is_cut(picture, pool) || appeared))
        {
            m_follower.forget();
            m_late = false;
        }
        m_fresh = false;
        if (!m_late)
        {
            fit_moving(picture, pool);
            m_palette = std::move(m_next);
            // The next picture of the same scene is as close to it, measured with turns of up to 20 degrees.
            m_error = m_sample.error(picture, m_palette, pool);
        }
        return m_palette;
    }

    const Palette &Tracker::still(
        const render::Image &picture, std::optional<uint32_t> background, size_t count, platform::ThreadPool *pool
    )
    {
        m_background = background;
        m_sample.read(picture, background, pool);
        std::vector<Lab> points;
        if (m_sample.cells().size() != 0)
        {
            points = fit(m_sample.cells(), count - (background ? 1 : 0), STILL_PASSES, pool);
        }
        m_palette = build(points, pool);
        m_fresh = true;
        m_late = false;
        return m_palette;
    }
} // namespace palette
