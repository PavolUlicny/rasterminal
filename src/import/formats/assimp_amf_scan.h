#pragma once

#include <optional>
#include <string>

namespace importer::assimp
{
    class Document;

    // The XML of an AMF file inside a zip archive, as the format allows and slicers write it.
    // Empty when the file is no archive or holds no .amf entry.
    [[nodiscard]] std::string unzipped_amf(const std::string &path);

    // The unit attribute of an AMF file's <amf> element, as written, or nullopt when it has
    // none or cannot be read. The scan reads bytes; the prechecks reject UTF-16 and UTF-32 AMF.
    [[nodiscard]] std::optional<std::string> amf_declared_unit(Document &document);
} // namespace importer::assimp
