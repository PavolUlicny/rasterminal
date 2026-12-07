#pragma once

// The shape of the options table (OPTIONS.md): one entry per option generates the command-line
// flag, the config-file key, --help, the help screen and the man page section, so they cannot
// disagree. Task 2.2a fills the table and the parser that reads it.

#include <cstdint>
#include <span>
#include <string_view>

namespace viewer
{
    enum class ValueKind : uint8_t
    {
        Switch,  // --x and --no-x
        Command, // takes no value and is not a setting (--help, --version, --formats, --info)
        Integer,
        Number,
        Word,   // one of `words`
        Text,   // free text: a name, a GPU selector
        Path,   // a file, or a filename template
        Size,   // WxH
        Color,  // sRGB, #rrggbb or r,g,b; --background-color takes one or two
        Vector, // X,Y,Z
    };

    // --help sections, in OPTIONS.md order. Developer options print under their own heading.
    enum class OptionSection : uint8_t
    {
        Files,
        Output,
        Look,
        Lighting,
        Camera,
        Animation,
        Developer,
    };

    struct OptionInfo
    {
        std::string_view name; // long name without dashes; also the config key
        char short_name = 0;   // 0 when the option has none
        ValueKind kind = ValueKind::Switch;
        // Word: the allowed words. Integer, Number and Size: words accepted besides a value, such
        // as `auto` and `none`.
        std::span<const std::string_view> words;
        std::string_view default_text; // as --help shows it, "measured" values included
        std::string_view value_name;   // placeholder in --help, such as "N" or "WxH"
        std::string_view help;
        OptionSection section = OptionSection::Files;
        bool config = true; // settable from the config file; false for commands and --config itself
    };
} // namespace viewer
