#pragma once

// Text measured and cut in terminal cells, for the layouts of this module.

#include "src/terminal/text.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace ui::cell_text
{
    inline uint32_t cells(std::string_view text)
    {
        return static_cast<uint32_t>(display_width(text));
    }

    // The longest run of whole code points from the start that is at most `width` cells wide.
    inline std::string_view prefix_within(std::string_view text, uint32_t width)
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
    inline std::string cut(std::string_view text, uint32_t width)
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
} // namespace ui::cell_text
