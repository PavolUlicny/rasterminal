#pragma once

#include "src/viewer/settings.h"

#include <optional>
#include <string>

namespace app
{
    // The usage error for an --output value this build cannot write yet, if any.
    [[nodiscard]] std::optional<std::string> unsupported_output(const std::string &path);

    // --output: loads `file`, renders one frame at --size (1920x1080 when unset) and writes the
    // PNG to `path`. Never queries the terminal or reads stdin. Returns the exit status.
    [[nodiscard]] int render_output(const viewer::Settings &settings, const std::string &path, const std::string &file);
} // namespace app
