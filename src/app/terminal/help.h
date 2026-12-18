#pragma once

#include <string>

namespace app
{
    // The --help text: usage, every option in the table by section, then the default key
    // bindings by section, at most 80 columns wide.
    [[nodiscard]] std::string help_text();
    // The man page's OPTIONS and KEYS sections as roff, from the same tables, for the block
    // between man/rasterminal.1's generated markers.
    [[nodiscard]] std::string man_reference();
} // namespace app
