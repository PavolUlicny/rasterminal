#pragma once

// Options reach Settings in two steps, so the config file's assignments can go first and the
// command line's after: read the arguments into assignments, then apply them in order.

#include "src/platform/expected.h"
#include "src/viewer/options.h"
#include "src/viewer/settings.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace viewer
{
    struct Assignment
    {
        const OptionInfo *option = nullptr;
        std::string value; // empty for a switch
        bool negated = false;
        std::string name; // as written (`--threads`, `-j`, a config key), for errors
    };

    struct CommandLine
    {
        std::vector<std::string> files;
        std::vector<Assignment> assignments; // command-line order

        bool help = false;
        bool version = false;
        bool formats = false;
        bool info = false;
        // At most one of these is set; the later of --config and --no-config wins.
        std::optional<std::string> config;
        bool no_config = false;
    };

    // Checks syntax and option names only; values are checked by apply.
    [[nodiscard]] platform::Expected<CommandLine, std::string> read_command_line(std::span<const std::string_view> args
    );

    // Returns the error, if any. A later assignment of the same option overwrites an earlier one.
    [[nodiscard]] std::optional<std::string> apply(Settings &settings, const Assignment &assignment);

    // Checks what needs every option and file at once. Returns the error, if any.
    [[nodiscard]] std::optional<std::string> validate(const Settings &settings, const CommandLine &line);
} // namespace viewer
