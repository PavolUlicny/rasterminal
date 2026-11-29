#pragma once

#include <string>
#include <string_view>

namespace importer::assimp
{
    // Checks a file before Assimp reads it, for importers that overflow, crash or loop on sizes
    // a file declares but does not hold, and for files Assimp reads but that hold no model.
    // `extension` is lowercase with its dot, two-part where Assimp registers one (".mesh.xml").
    // Returns an empty string when Assimp may read the file, otherwise the reason.
    [[nodiscard]] std::string precheck(std::string_view extension, const std::string &path);

    // The up axis an OpenGEX file declares in its Metric structure: 'x', 'y' or 'z', or 0 when it
    // declares none or cannot be read. OpenGEX defaults to Z up.
    [[nodiscard]] char ogex_declared_up_axis(const std::string &path);
} // namespace importer::assimp
