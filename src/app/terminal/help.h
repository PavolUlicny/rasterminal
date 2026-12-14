#pragma once

#include <string>

namespace app
{
    // The --help text: usage, every option in the table by section, then the default key
    // bindings by section, at most 80 columns wide.
    [[nodiscard]] std::string help_text();
} // namespace app
