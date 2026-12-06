#pragma once

#include <optional>
#include <string>

namespace importer::assimp
{
    // The unit attribute of an AMF file's <amf> element, as written, or nullopt when it has
    // none or cannot be read. The scan reads bytes; the prechecks reject UTF-16 and UTF-32 AMF.
    [[nodiscard]] std::optional<std::string> amf_declared_unit(const std::string &path);
} // namespace importer::assimp
