#pragma once

#include <optional>
#include <string>

namespace platform
{
    // The per-user config file, UTF-8: $XDG_CONFIG_HOME/rasterminal/config when that variable is
    // an absolute path, else $HOME/.config/rasterminal/config ($HOME/Library/Application
    // Support/rasterminal/config on macOS), and %APPDATA%\rasterminal\config on Windows. Empty
    // when the system names no such directory (HOME unset or empty). The file may not exist.
    [[nodiscard]] std::optional<std::string> default_config_path();
} // namespace platform
