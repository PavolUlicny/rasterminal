#pragma once

// The config file: UTF-8 with an optional BOM, LF or CRLF lines, each blank, a comment ('#' first),
// `key = value` or `key.<action> = <key>`. A key is an option's long name; the value is what the
// command line takes after `--key`, and a switch takes `true` or `false`. No quoting: everything
// after the first '=' is the value, '#' included.

#include "src/platform/expected.h"
#include "src/viewer/actions.h"
#include "src/viewer/command_line.h"
#include "src/viewer/settings.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace viewer
{
    struct ConfigAssignment
    {
        Assignment assignment; // `name` is the key as written
        size_t line = 0;       // from 1
    };

    // The input module resolves the key text, so it is kept as written.
    struct KeyBinding
    {
        Action action = Action::OrbitLeft;
        std::string key;
        size_t line = 0; // from 1
    };

    struct Config
    {
        std::string file;                          // as named, for errors
        std::vector<ConfigAssignment> assignments; // file order
        std::vector<KeyBinding> bindings;          // file order
    };

    // Checks syntax, keys and action names; apply checks the values when the settings are
    // resolved. Errors read "<file>:<line>: <message>".
    [[nodiscard]] platform::Expected<Config, std::string> read_config(std::string_view text, std::string_view file);

    // Reads the file the command line selects: --config's, else the platform file, and none with
    // --no-config. A missing platform file gives an empty config; a missing --config file, or a
    // file that exists but cannot be read, is an error.
    [[nodiscard]] platform::Expected<Config, std::string> load_config(const CommandLine &line);

    // The defaults, then the config's assignments, then the command line's, so the command line
    // wins. Returns the first error; one from the config names its file and line.
    [[nodiscard]] platform::Expected<Settings, std::string>
    resolve_settings(const Config &config, const CommandLine &line);
} // namespace viewer
