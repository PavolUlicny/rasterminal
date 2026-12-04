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

    // The parameters an OpenGEX CameraObject states, as written, before the metrics apply.
    // OpenGEX 2.0 names the horizontal angle "fov" or "fovx" and the vertical one "fovy".
    // Assimp reads every attrib that starts with "fov" as the horizontal angle, and gives an
    // object's parameters to the camera node it read last rather than to the nodes that
    // reference the object.
    struct OgexCamera
    {
        std::optional<double> fovx;
        std::optional<double> fovy;
        std::optional<double> znear;
        std::optional<double> zfar;
    };

    // The cameras of an OpenGEX file by the Name of the CameraNode that references them, which
    // Assimp gives the camera. A name two camera nodes share is left out, and so is a node
    // without a Name or whose reference names no CameraObject. Empty when the file cannot be
    // read.
    [[nodiscard]] std::map<std::string, OgexCamera> ogex_cameras(const std::string &path);

    // The value of an OpenDDL float literal, or nullopt when `literal` is none. Hex, octal and
    // binary literals give the bits of a 32-bit float.
    [[nodiscard]] std::optional<double> ogex_float(std::string_view literal);
} // namespace importer::assimp
