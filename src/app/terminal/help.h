#pragma once

#include <string>

namespace app
{
    // The --help text: usage, then every option in the table by section, at most 80 columns wide.
    [[nodiscard]] std::string help_text();
} // namespace app
