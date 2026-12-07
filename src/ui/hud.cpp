#include "src/ui/hud.h"

#include "src/terminal/text.h"
#include "src/ui/cells.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ui
{
    namespace
    {
        constexpr uint32_t GAP = 2; // blank cells between fields, and the least between the columns

        uint32_t cells(std::string_view text)
        {
            return static_cast<uint32_t>(display_width(text));
        }

        // The longest run of whole code points from the start that is at most `width` cells wide.
        std::string_view prefix_within(std::string_view text, uint32_t width)
        {
            size_t end = 0;
            while (end < text.size())
            {
                const size_t next = end + text_detail::decode_utf8(text.data() + end, text.size() - end).len;
                if (cells(text.substr(0, next)) > width)
                {
                    break;
                }
                end = next;
            }
            return text.substr(0, end);
        }

        // At most `width` cells, ending in "..." when cut and the width leaves room for one
        // more cell besides it.
        std::string cut(std::string_view text, uint32_t width)
        {
            constexpr std::string_view ELLIPSIS = "...";
            if (cells(text) <= width)
            {
                return std::string(text);
            }
            if (width <= ELLIPSIS.size())
            {
                return std::string(prefix_within(text, width));
            }
            std::string out(prefix_within(text, width - static_cast<uint32_t>(ELLIPSIS.size())));
            out += ELLIPSIS;
            return out;
        }

        struct Placed
        {
            std::string text;
            uint32_t width = 0;
            bool shown = true;
        };

        size_t column_index(Column column)
        {
            return column == Column::Left ? 0 : 1;
        }

        uint32_t row_width(std::span<const Field> fields, std::span<const Placed> placed)
        {
            uint32_t width[2] = { 0, 0 };
            uint32_t count[2] = { 0, 0 };
            for (size_t i = 0; i < fields.size(); ++i)
            {
                if (!placed[i].shown)
                {
                    continue;
                }
                const size_t c = column_index(fields[i].column);
                width[c] += (count[c] > 0 ? GAP : 0) + placed[i].width;
                ++count[c];
            }
            return width[0] + width[1] + (count[0] > 0 && count[1] > 0 ? GAP : 0);
        }

        // Indices in the order fields give up space: lowest priority first, and on a tie the
        // field later in bar order (left column, then right) first.
        std::vector<size_t> give_up_order(std::span<const Field> fields)
        {
            std::vector<size_t> order(fields.size());
            std::iota(order.begin(), order.end(), size_t{ 0 });
            const auto bar_position = [fields](size_t i) { return std::pair(column_index(fields[i].column), i); };
            std::ranges::sort(
                order,
                [fields, bar_position](size_t a, size_t b)
                {
                    if (fields[a].priority != fields[b].priority)
                    {
                        return fields[a].priority < fields[b].priority;
                    }
                    return bar_position(a) > bar_position(b);
                }
            );
            return order;
        }
    } // namespace

    CellLayout layout_hud(std::span<const Field> fields, uint32_t cols)
    {
        CellLayout layout{ cols, 1, {} };
        if (cols == 0)
        {
            return layout;
        }

        std::vector<Placed> placed(fields.size());
        std::ranges::transform(
            fields, placed.begin(), [](const Field &field) { return Placed{ field.text, cells(field.text), true }; }
        );
        const auto fits = [&] { return row_width(fields, placed) <= cols; };
        const auto set_text = [](Placed &p, std::string text)
        {
            p.width = cells(text);
            p.text = std::move(text);
        };

        size_t shown = fields.size();
        for (const size_t i : give_up_order(fields))
        {
            if (fits())
            {
                break;
            }
            const Field &field = fields[i];
            Placed &p = placed[i];
            if (!field.short_text.empty() && cells(field.short_text) < p.width)
            {
                set_text(p, field.short_text);
                if (fits())
                {
                    break;
                }
            }
            if (field.min_width != 0)
            {
                const uint32_t overflow = row_width(fields, placed) - cols;
                const uint32_t target = std::max(field.min_width, p.width > overflow ? p.width - overflow : 0);
                if (target < p.width)
                {
                    set_text(p, cut(p.text, target));
                    if (fits())
                    {
                        break;
                    }
                }
            }
            if (shown == 1)
            {
                set_text(p, cut(p.text, cols));
                break;
            }
            p.shown = false;
            --shown;
        }

        uint32_t right_width = 0;
        bool right_any = false;
        for (size_t i = 0; i < fields.size(); ++i)
        {
            if (placed[i].shown && fields[i].column == Column::Right)
            {
                right_width += (right_any ? GAP : 0) + placed[i].width;
                right_any = true;
            }
        }
        // Spans go out left to right: the left column, then the right.
        for (const Column column : { Column::Left, Column::Right })
        {
            uint32_t col = column == Column::Left ? 0 : cols - right_width;
            for (size_t i = 0; i < fields.size(); ++i)
            {
                if (!placed[i].shown || fields[i].column != column)
                {
                    continue;
                }
                if (!placed[i].text.empty())
                {
                    layout.spans.push_back({ 0, col, std::move(placed[i].text), fields[i].role });
                }
                col += placed[i].width + GAP;
            }
        }
        return layout;
    }
} // namespace ui
