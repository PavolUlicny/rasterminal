#include "src/terminal/terminals.h"

#include <algorithm>
#include <climits>
#include <compare>
#include <cstddef>
#include <cstdint>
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

        constexpr BlockGlyphs FULL = BlockGlyphs::Full;
        // Of a terminal that keeps every image that shows. More only cost bytes.
        constexpr uint32_t ENOUGH_IMAGES = 40;

        // The first row that fits counts.
        constexpr Row ROWS[] = {
            { .name = "kitty(", .quirks = { .glyphs = FULL, .erases_in_color = true } },
            // Ghostty 1.4 refuses the broken PNG, 1.3 does not.
            { .name = "ghostty ", .quirks = { .png_unproven = true, .glyphs = FULL, .erases_in_color = true } },
            { .name = "Konsole ",
              .quirks = { .png_unproven = true,
                          .most_sixel_images = ENOUGH_IMAGES,
                          .sixel_over_sixel = true,
                          .glyphs = FULL,
                          .erases_in_color = true } },
            { .name = "WezTerm ",
              .quirks = { .png_unproven = true,
                          .most_sixel_images = ENOUGH_IMAGES,
                          .sixel_over_sixel = true,
                          .glyphs = FULL,
                          .erases_in_color = true } },
            // It draws each new pair on a canvas and reads it back, 46 ms for 1000 of them.
            { .name = "xterm.js(",
              .quirks = { .png_unproven = true,
                          .most_sixel_images = ENOUGH_IMAGES,
                          .glyphs = FULL,
                          .erases_in_color = true,
                          .slow_new_cells = true } },
            // The limit is 600,000 bytes with the escape around the image.
            { .name = "XTerm(",
              .first = { 386, 0 },
              .last = { 392, INT_MAX },
              .quirks = { .sixel_max_bytes = 590000, .glyphs = FULL, .erases_in_color = true } },
            { .name = "XTerm(", .quirks = { .glyphs = FULL, .erases_in_color = true } },
            { .name = "foot(",
              .last = { 1, 16 },
              .quirks = { .cell_from_window = true,
                          .most_sixel_images = ENOUGH_IMAGES,
                          .sixel_over_sixel = true,
                          .glyphs = FULL,
                          .erases_in_color = true } },
            { .name = "foot(",
              .quirks = { .most_sixel_images = ENOUGH_IMAGES,
                          .sixel_over_sixel = true,
                          .glyphs = FULL,
                          .erases_in_color = true } },
            { .name = "mlterm(",
              .quirks = { .most_sixel_images = ENOUGH_IMAGES,
                          .sixel_over_sixel = true,
                          .glyphs = FULL,
                          .erases_in_color = true } },
            { .name = "contour ",
              .quirks = { .most_sixel_images = ENOUGH_IMAGES,
                          .sixel_over_sixel = true,
                          .glyphs = FULL,
                          .erases_in_color = true } },
            { .name = "VTE(",
              .quirks = { .most_sixel_images = ENOUGH_IMAGES, .glyphs = FULL, .erases_in_color = true } },
            { .name = "iTerm2 ",
              .quirks = { .most_sixel_images = ENOUGH_IMAGES, .glyphs = FULL, .erases_in_color = true } },
            { .name = "Rio ",
              .quirks = { .most_sixel_images = ENOUGH_IMAGES, .glyphs = FULL, .erases_in_color = true } },
            { .name = "mintty ", .quirks = { .glyphs = FULL, .erases_in_color = true } },
            // What it has for glyphs is up to the terminals that watch it (capabilities_of).
            { .name = "tmux ",
              .last = { 3, 5 },
              .quirks = { .erases_in_color = true, .most_bytes_per_cell = OLD_TMUX_BYTES_PER_CELL } },
            { .name = "tmux ", .quirks = { .erases_in_color = true } },
        };

        // Of the terminals that did not always answer XTVERSION or still do not.
        constexpr std::string_view TERMS[] = { "alacritty", "contour", "foot",    "ghostty",       "konsole",
                                               "mlterm",    "rio",     "wezterm", "xterm-ghostty", "xterm-kitty" };

        // The Windows consoles and Windows Terminal, which alone of them knows mode 2026.
        constexpr int CONSOLE_DEVICE_TYPE = 0;
        constexpr int CONSOLE_DEVICE_VERSION = 10;
        constexpr int APPLE_TERMINAL_DEVICE_TYPE = 1;
        constexpr int APPLE_TERMINAL_DEVICE_VERSION = 95;
        // Of VTE, whose older versions do not answer XTVERSION.
        constexpr int VTE_DEVICE_TYPES[] = { 61, 65 };

        // Only what blocks mode needs, for a terminal that does not give its name.
        Quirks unnamed(const Identity &identity) noexcept
        {
            const Quirks draws_blocks = { .glyphs = FULL, .erases_in_color = true };
            const auto device = [&identity](int type, int version)
            { return identity.device_type == type && identity.device_version == version; };
            if (std::ranges::any_of(TERMS, [&](std::string_view term) { return identity.term.starts_with(term); }) ||
                std::ranges::count(VTE_DEVICE_TYPES, identity.device_type) != 0 ||
                device(APPLE_TERMINAL_DEVICE_TYPE, APPLE_TERMINAL_DEVICE_VERSION))
            {
                return draws_blocks;
            }
            if (device(CONSOLE_DEVICE_TYPE, CONSOLE_DEVICE_VERSION))
            {
                return identity.synchronized_output
                           ? Quirks{ .most_sixel_images = ENOUGH_IMAGES, .glyphs = FULL, .erases_in_color = true }
                           : Quirks{ .erases_in_color = true };
            }
            return {};
        }

        // mintty is known by its DA2 reply alone: a Windows program under mintty talks to a console
        // in between, which answers DA2 for itself and lets mintty's XTVERSION reply through late.
        constexpr int MINTTY_DEVICE_TYPE = 77;
        // mintty ends an update of mode 2026, which it does not report, after 150 ms. This older
        // form takes its own limit, 420 ms at most.
        constexpr Quirks MINTTY = {
            .sixel_clear_every = 20,
            .frame_marks = { .begin = "\033P=1;420s\033\\", .end = "\033P=2s\033\\" },
            .glyphs = FULL,
            .erases_in_color = true,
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

    Quirks quirks_of(const Identity &identity) noexcept
    {
        if (identity.device_type == MINTTY_DEVICE_TYPE)
        {
            return MINTTY;
        }
        if (identity.version.empty())
        {
            return unnamed(identity);
        }
        for (const Row &row : ROWS)
        {
            if (identity.version.starts_with(row.name))
            {
                const Version number = take_version(identity.version.substr(row.name.size()));
                if (number >= row.first && number <= row.last)
                {
                    return row.quirks;
                }
            }
        }
        return {};
    }
} // namespace terminal
