#include "src/terminal/terminals.h"

#include <climits>
#include <compare>
#include <cstddef>
#include <string_view>

namespace terminal
{
    namespace
    {
        struct Version
        {
            int major = 0;
            int minor = 0;

            friend std::strong_ordering operator<=>(const Version &, const Version &) = default;
        };

        constexpr Version ANY_LATER = { INT_MAX, INT_MAX };

        struct Row
        {
            // The start of the XTVERSION text, up to the version number.
            std::string_view name;
            Version first;
            Version last = ANY_LATER;
            Quirks quirks;
        };

        constexpr Row ROWS[] = {
            // Ghostty 1.4 refuses the broken PNG, 1.3 does not.
            { .name = "ghostty ", .quirks = { .png_unproven = true } },
            { .name = "Konsole ", .quirks = { .png_unproven = true } },
            { .name = "WezTerm ", .quirks = { .png_unproven = true } },
            { .name = "xterm.js(", .quirks = { .png_unproven = true } },
            // The limit is 600,000 bytes with the escape around the image.
            { .name = "XTerm(",
              .first = { 386, 0 },
              .last = { 392, INT_MAX },
              .quirks = { .sixel_max_bytes = 590000 } },
            { .name = "foot(", .last = { 1, 16 }, .quirks = { .cell_from_window = true } },
        };

        // mintty is known by its DA2 reply alone: a Windows program under mintty talks to a console
        // in between, which answers DA2 for itself and lets mintty's XTVERSION reply through late.
        constexpr int MINTTY_DEVICE_TYPE = 77;
        // mintty ends an update of mode 2026, which it does not report, after 150 ms. This older
        // form takes its own limit, 420 ms at most.
        constexpr Quirks MINTTY = {
            .sixel_clear_every = 20,
            .frame_marks = { .begin = "\033P=1;420s\033\\", .end = "\033P=2s\033\\" },
        };

        // The number at the start of `text`, which moves past it; 0 without one.
        int take_number(std::string_view &text) noexcept
        {
            constexpr int MAX = 1000000;
            int value = 0;
            size_t i = 0;
            for (; i < text.size() && text[i] >= '0' && text[i] <= '9'; i++)
            {
                value = value < MAX ? (value * 10) + (text[i] - '0') : value;
            }
            text.remove_prefix(i);
            return value;
        }

        // "major.minor" at the start of `text`.
        Version take_version(std::string_view text) noexcept
        {
            Version version;
            version.major = take_number(text);
            if (text.starts_with('.'))
            {
                text.remove_prefix(1);
                version.minor = take_number(text);
            }
            return version;
        }
    } // namespace

    Quirks quirks_of(std::string_view version, int device_type) noexcept
    {
        if (device_type == MINTTY_DEVICE_TYPE)
        {
            return MINTTY;
        }
        for (const Row &row : ROWS)
        {
            if (version.starts_with(row.name))
            {
                const Version number = take_version(version.substr(row.name.size()));
                if (number >= row.first && number <= row.last)
                {
                    return row.quirks;
                }
            }
        }
        return {};
    }
} // namespace terminal
