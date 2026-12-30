#include "src/output/sixel/sixel.h"

#include "src/output/escape.h"
#include "src/terminal/cielab.h"
#include "src/terminal/color.h"

#include <array>
#include <cstdint>
#include <limits>
#include <string>

namespace sixel
{
    // Rounding each channel by itself can miss the nearest color by a visible step in dark ones.
    Color register_color(Lab color) noexcept
    {
        const Color near = srgb8_from_cielab(color);
        const std::array<uint32_t, 3> middle = { channel_pct(near.r), channel_pct(near.g), channel_pct(near.b) };
        // One below, the same or one above, without leaving 0 to 100.
        const auto step = [](uint32_t pct, uint32_t which) {
            return channel_from_pct(
                which == 0   ? pct - (pct > 0 ? 1 : 0)
                : which == 1 ? pct
                             : pct + (pct < 100 ? 1 : 0)
            );
        };
        Color best = near;
        float least = std::numeric_limits<float>::max();
        for (uint32_t i = 0; i < 27; i++)
        {
            const Color candidate{ step(middle[0], i / 9), step(middle[1], i / 3 % 3), step(middle[2], i % 3) };
            const Lab lab = cielab_from_srgb8(candidate);
            const float L = lab.L - color.L;
            const float a = lab.a - color.a;
            const float b = lab.b - color.b;
            const float distance = (L * L) + (a * a) + (b * b);
            if (distance < least)
            {
                least = distance;
                best = candidate;
            }
        }
        return best;
    }

    void append_register(std::string &out, uint32_t index, Color color)
    {
        out += '#';
        output::detail::append_uint(out, index);
        out += ";2";
        for (const uint8_t channel : { color.r, color.g, color.b })
        {
            out += ';';
            output::detail::append_uint(out, channel_pct(channel));
        }
    }

    void append_header(std::string &out, uint32_t width, uint32_t height)
    {
        out += "\033P0;0;0q\"1;1;";
        output::detail::append_uint(out, width);
        out += ';';
        output::detail::append_uint(out, height);
    }
} // namespace sixel
