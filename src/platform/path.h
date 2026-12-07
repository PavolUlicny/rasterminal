#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace platform
{
    // Paths cross the program as UTF-8 in std::string. C++20 spells UTF-8 as char8_t, so the
    // bytes are copied across rather than reinterpreted, which char8_t aliasing would forbid.
    inline std::filesystem::path utf8_path(std::string_view utf8)
    {
        return { std::u8string(utf8.begin(), utf8.end()) };
    }

    inline std::string path_utf8(const std::filesystem::path &path)
    {
        const std::u8string utf8 = path.u8string();
        return { utf8.begin(), utf8.end() };
    }
} // namespace platform
