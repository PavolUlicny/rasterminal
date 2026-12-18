#pragma once

#include <charconv>
#include <string_view>
#include <system_error>

namespace importer
{
    // Blender 2.80 made light energy radiometric: watts for point, spot and area lights and watts
    // per square metre for sun lights. Whether `version`, which starts with Blender's
    // "major.minor", is 2.80 or later.
    [[nodiscard]] inline bool blender_lights_are_watts(std::string_view version)
    {
        const char *const begin = version.data();
        const char *const end = begin + version.size();
        unsigned major = 0;
        unsigned minor = 0;
        const auto [point, major_error] = std::from_chars(begin, end, major);
        if (major_error != std::errc{} || point == end || *point != '.')
        {
            return false;
        }
        if (std::from_chars(point + 1, end, minor).ec != std::errc{})
        {
            return false;
        }
        return major > 2 || (major == 2 && minor >= 80);
    }
} // namespace importer
