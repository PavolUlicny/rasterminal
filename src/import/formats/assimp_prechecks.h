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
} // namespace importer::assimp
