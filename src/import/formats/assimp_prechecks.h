#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace importer::assimp
{
    // Checks a file before Assimp reads it, for importers that overflow, crash or loop on sizes
    // a file declares but does not hold, and for files Assimp reads but that hold no model.
    // `extension` is lowercase with its dot, two-part where Assimp registers one (".mesh.xml").
    // Returns an empty string when Assimp may read the file, otherwise the reason.
    [[nodiscard]] std::string precheck(std::string_view extension, const std::string &path);

    // The strings an OpenGEX file's up Metric structure holds, as written, or nullopt when it
    // has none or cannot be read. The spec allows exactly one, "y" or "z", and defaults to "z".
    [[nodiscard]] std::optional<std::vector<std::string>> ogex_declared_up_axis(const std::string &path);

    // What a Collada file declares in its <asset> block: the unit in meters (0 when the file
    // states none) and the up axis 'x', 'y' or 'z' (Collada defaults to Y up). `read` is false
    // when the block could not be found in the file's first megabyte as UTF-8 text (UTF-16
    // files, archives); the importer then leaves Assimp's own unit and axis conversion on.
    struct ColladaAsset
    {
        bool read = false;
        double meters_per_unit = 0.0;
        char up = 'y';
    };

    [[nodiscard]] ColladaAsset collada_declared_asset(const std::string &path);
} // namespace importer::assimp
