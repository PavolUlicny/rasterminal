#include "src/output/sixel/encoder.h"

#include "src/output/palette/map.h"
#include "src/output/palette/tracker.h"
#include "src/output/parallel.h"
#include "src/output/sixel/bands.h"
#include "src/output/sixel/changed_box.h"
#include "src/output/sixel/flat_areas.h"
#include "src/output/sixel/sixel.h"
#include "src/output/sixel/sixel_rungs.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/terminal/color.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace sixel
{
    namespace
    {
        // Bands of a task, at least. Fixed, so that nothing depends on the number of threads.
        constexpr uint32_t TASK_BANDS = 3;
        constexpr size_t TASK_SQUARES = 2; // rows of them

        constexpr uint32_t divided_up(uint32_t value, uint32_t by) noexcept
        {
            return (value + by - 1) / by;
        }
    } // namespace

    Encoder::Encoder(platform::ThreadPool *pool, bool boxes)
        : m_pool(pool), m_boxes(boxes), m_tracker(register_color), m_mapper(output::detail::slot_count(pool)),
          m_slots(output::detail::slot_count(pool))
    {
    }

    render::Image Encoder::flattened(const Frame &frame)
    {
        const render::Image &image = frame.image;
        const size_t row_bytes = size_t{ image.width } * 4;
        const Pixels pixels{ .data = m_flat.reserve(row_bytes * image.height),
                             .width = image.width,
                             .height = image.height };
        const Flattening how{ .limit = frame.look.flat_limit, .pixel = frame.look.pixel, .unit = frame.look.flat_unit };
        const uint32_t side = flat_square(how);
        output::detail::for_ranges(
            m_pool, divided_up(image.height, side), TASK_SQUARES,
            [&](size_t begin, size_t end, size_t /*slot*/)
            {
                for (size_t y = begin * side; y < std::min<size_t>(image.height, end * side); y++)
                {
                    std::memcpy(pixels.at(0, static_cast<uint32_t>(y)), image.row(static_cast<uint32_t>(y)), row_bytes);
                }
                flatten(pixels, how, static_cast<uint32_t>(begin), static_cast<uint32_t>(end));
            }
        );
        return { .width = image.width, .height = image.height, .stride = row_bytes, .pixels = pixels.data };
    }

    void Encoder::draw(const Frame &frame)
    {
        const Look &look = frame.look;
        const render::Image image = look.flat_limit > 0 ? flattened(frame) : frame.image;
        const std::optional<uint32_t> background = palette::find_background(image);
        if (frame.whole)
        {
            m_changed.forget();
        }
        m_box = { .left = 0, .top = 0, .right = frame.full.width, .bottom = frame.full.height };
        if (m_boxes)
        {
            m_box = m_changed.next(
                image, background, { .full = frame.full, .pixel = look.pixel, .cell = frame.cell }, m_pool
            );
        }
        m_mapper.use(
            look.exact ? m_tracker.still(image, background, look.colors, m_pool)
                       : m_tracker.follow(image, background, look.colors, m_pool)
        );

        lay_out(frame.starts, look.pixel);
        // The fit takes the longest, so it comes first.
        const size_t fits = m_tracker.fits_next() ? 1 : 0;
        output::detail::for_ranges(
            m_pool, m_group_count + fits, 1,
            [&](size_t begin, size_t end, size_t slot)
            {
                for (size_t task = begin; task < end; task++)
                {
                    if (task < fits)
                    {
                        m_tracker.fit_next(image);
                    }
                    else
                    {
                        draw_group(image, look, m_groups[task - fits], slot);
                    }
                }
            }
        );
    }

    void Encoder::lay_out(std::span<const uint32_t> starts, uint32_t pixel)
    {
        // A task starts where a band and a pixel of the image do.
        const uint32_t together = std::lcm(BAND_ROWS, pixel) / BAND_ROWS;
        const uint32_t group_bands = divided_up(TASK_BANDS, together) * together;
        const uint32_t height = m_box.height();
        m_bands.clear();
        m_group_count = 0;
        uint32_t top = 0;
        const auto lay = [&](uint32_t bottom)
        {
            while (top < bottom)
            {
                if (m_group_count == m_groups.size())
                {
                    m_groups.emplace_back();
                }
                Group &group = m_groups[m_group_count++];
                group.first = static_cast<uint32_t>(m_bands.size());
                for (group.count = 0; group.count < group_bands && top < bottom; group.count++)
                {
                    m_bands.push_back({ .top = top, .height = std::min(BAND_ROWS, bottom - top) });
                    top += m_bands.back().height;
                }
            }
        };
        for (const uint32_t start : starts)
        {
            lay(start);
        }
        lay(height);
    }

    void Encoder::draw_group(const render::Image &image, const Look &look, Group &group, size_t slot)
    {
        Slot &own = m_slots[slot];
        group.text.clear();
        const uint32_t pixel = look.pixel;
        // The rows of the box that this maps at once.
        const uint32_t step = std::lcm(BAND_ROWS, pixel);
        Band *band = m_bands.data() + group.first;
        const uint32_t begin = band->top;
        const uint32_t end = band[group.count - 1].top + band[group.count - 1].height;
        const uint32_t columns = divided_up(m_box.width(), pixel);
        // Noise needs no second row: exact pictures have no larger pixels.
        const bool twice = pixel > 1;
        for (uint32_t top = begin; top < end; top += step)
        {
            const uint32_t height = std::min(step, end - top);
            const palette::Area area{ .x = m_box.left / pixel,
                                      .y = (m_box.top + top) / pixel,
                                      .width = columns,
                                      .height = divided_up(height, pixel) };
            const size_t numbers = size_t{ columns } * area.height;
            uint8_t *const first = own.numbers.reserve(twice ? numbers * 2 : numbers);
            uint8_t *const second = twice ? first + numbers : nullptr;
            m_mapper.map(
                image, area, { .mix = look.exact ? palette::Mix::Noise : palette::Mix::Rows }, first, second, slot
            );
            for (uint32_t above = 0; above < height; above += BAND_ROWS, band++)
            {
                BandRows rows;
                for (uint32_t r = 0; r < band->height; r++)
                {
                    const uint8_t *from = twice && r % 2 != 0 ? second : first;
                    const uint8_t *row = from + (size_t{ (above + r) / pixel } * columns);
                    size_t place = 0;
                    while (place < rows.count && rows.row[place] != row)
                    {
                        place++;
                    }
                    if (place == rows.count)
                    {
                        rows.row[rows.count++] = row;
                    }
                    rows.bits[place] |= static_cast<uint8_t>(1u << r);
                }
                band->text = &group.text;
                band->begin = group.text.size();
                own.writer.append(group.text, rows, { .columns = columns, .pixel = pixel, .pixels = m_box.width() });
                band->end = group.text.size();
                band->used = own.writer.used();
            }
        }
    }

    void Encoder::append_image(std::string &out, uint32_t top, uint32_t bottom) const
    {
        const auto begin = std::ranges::lower_bound(m_bands, top, {}, &Band::top);
        const auto end = std::ranges::lower_bound(begin, m_bands.end(), bottom, {}, &Band::top);
        const std::span<const Band> bands(begin, end);
        Registers used;
        used.set(0); // it colors what nothing covers
        for (const Band &band : bands)
        {
            used |= band.used;
        }
        append_header(out, m_box.width(), bottom - top);
        const std::vector<Color> &colors = m_mapper.palette().colors;
        for (size_t i = 0; i < colors.size(); i++)
        {
            if (used.test(i))
            {
                append_register(out, static_cast<uint32_t>(i), colors[i]);
            }
        }
        for (const Band &band : bands)
        {
            if (band.top != top)
            {
                out += '-';
            }
            out.append(*band.text, band.begin, band.end - band.begin);
        }
        out += FOOTER;
    }
} // namespace sixel
