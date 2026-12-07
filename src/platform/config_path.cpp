#include "src/platform/config_path.h"

#include <optional>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// After windows.h, which these need.
#include <knownfolders.h>
#include <objbase.h>
#include <shlobj.h>
// Windows defines near and far as macros.
#undef near
#undef far
#else
#include <cstdlib>
#include <string_view>
#endif

namespace platform
{
#ifdef _WIN32
    std::optional<std::string> default_config_path()
    {
        PWSTR folder = nullptr;
        const HRESULT result = SHGetKnownFolderPath(FOLDERID_RoamingAppData, KF_FLAG_DEFAULT, nullptr, &folder);
        std::optional<std::string> path;
        if (SUCCEEDED(result) && folder != nullptr && folder[0] != L'\0')
        {
            const int size = WideCharToMultiByte(CP_UTF8, 0, folder, -1, nullptr, 0, nullptr, nullptr);
            std::string utf8(size > 0 ? static_cast<size_t>(size) : 0, '\0');
            if (size > 1 && WideCharToMultiByte(CP_UTF8, 0, folder, -1, utf8.data(), size, nullptr, nullptr) == size)
            {
                utf8.pop_back(); // the terminating NUL that `size` counts
                path = utf8 + "\\rasterminal\\config";
            }
        }
        // The call allocates the string even when it fails.
        CoTaskMemFree(folder);
        return path;
    }
#else
    std::optional<std::string> default_config_path()
    {
        // Nothing in the program writes the environment, so reading it races with nothing.
        const char *xdg = std::getenv("XDG_CONFIG_HOME"); // NOLINT(concurrency-mt-unsafe)
        // The XDG base directory specification ignores a relative value.
        if (xdg != nullptr && xdg[0] == '/')
        {
            return std::string(xdg) + "/rasterminal/config";
        }
        const char *home = std::getenv("HOME"); // NOLINT(concurrency-mt-unsafe)
        if (home == nullptr || home[0] == '\0')
        {
            return std::nullopt;
        }
#ifdef __APPLE__
        constexpr std::string_view RELATIVE = "/Library/Application Support/rasterminal/config";
#else
        constexpr std::string_view RELATIVE = "/.config/rasterminal/config";
#endif
        return std::string(home) + std::string(RELATIVE);
    }
#endif
} // namespace platform
