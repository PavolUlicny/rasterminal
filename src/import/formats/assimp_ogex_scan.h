#pragma once

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace importer::assimp
{
    // The values of an OpenGEX file's Metric structures by key, which Assimp parses but drops:
    // string and number literals as written, quotes included. Empty when the file cannot be
    // read. The spec gives each key a single value, and defaults "distance" (meters per
    // unit), "angle" (radians per unit) and "time" to 1 and "up" to "z".
    [[nodiscard]] std::map<std::string, std::vector<std::string>> ogex_declared_metrics(const std::string &path);

    // The value of an OpenDDL float literal, or nullopt when `literal` is none. Hex, octal and
    // binary literals give the bits of a 32-bit float.
    [[nodiscard]] std::optional<double> ogex_float(std::string_view literal);
} // namespace importer::assimp
